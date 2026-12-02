"""The serving engine: sequences, scheduler, batch building, sampling.

Each call to step() runs one forward pass over a packed batch:
  - every running sequence gets its next chunk (one token when decoding, up to the token budget when prefilling)
  - in 'continuous' mode, waiting requests join as soon as there is room in the token budget and the KV cache
  - in 'static' mode, a group of requests is admitted only when the previous group has completely finished
When the cache runs out of blocks, the most recently arrived running sequence is preempted: its blocks are freed
and it is recomputed later from its prompt and the tokens it had already produced.
"""
import itertools
import time
from collections import deque
from dataclasses import dataclass, field

import torch

from .kv_cache import BlockManager, KVCache
from .model import Qwen3Model, kv_bytes_per_token
from .paths import MODEL_PATH

EOS_IDS = (151645, 151643)   # <|im_end|>, <|endoftext|>


@dataclass
class SamplingParams:
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    ignore_eos: bool = False
    stop_token_ids: tuple = EOS_IDS


_ids = itertools.count()


@dataclass
class Seq:
    prompt_ids: list
    params: SamplingParams
    id: int = field(default_factory=lambda: next(_ids))
    all_ids: list = None
    out_ids: list = field(default_factory=list)
    blocks: list = field(default_factory=list)
    block_hashes: list = field(default_factory=list)
    hashed_blocks: int = 0
    num_computed: int = 0
    num_cached_tokens: int = 0
    status: str = 'waiting'
    finish_reason: str = None
    arrival: float = field(default_factory=time.perf_counter)
    first_token_time: float = None
    finish_time: float = None
    preempted: int = 0

    def __post_init__(self):
        self.all_ids = list(self.prompt_ids)


@dataclass
class AttnMeta:
    slot_mapping: torch.Tensor
    dec_q_idx: torch.Tensor = None
    dec_kv_slots: torch.Tensor = None
    dec_mask: torch.Tensor = None
    dec_block_tables: torch.Tensor = None
    dec_lens: torch.Tensor = None
    block_size: int = 16
    prefills: list = field(default_factory=list)
    # variable-length prefill (one fused call for every prompt chunk in the step)
    pre_q_idx: torch.Tensor = None
    pre_kv_slots: torch.Tensor = None
    pre_cu_q: torch.Tensor = None
    pre_cu_k: torch.Tensor = None
    pre_max_q: int = 0
    pre_max_k: int = 0


@dataclass
class StepOutput:
    seq: Seq
    token: int
    finished: bool


class Engine:
    def __init__(self, model_path=MODEL_PATH, quant=None, mode='continuous', block_size=16, max_num_seqs=128,
                 max_batched_tokens=2048, prefix_caching=False, max_model_len=4096, activation_reserve_gb=1.3,
                 num_blocks=None, device='cuda', attn='torch', cuda_graphs=False, prefill_attn='loop', watermark=1):
        assert mode in ('continuous', 'static') and attn in ('torch', 'triton')
        self.attn = attn
        self.watermark = watermark           # free blocks kept per running sequence when admitting new requests
        assert prefill_attn in ('loop', 'varlen')
        self.prefill_attn = prefill_attn
        self.mode, self.block_size = mode, block_size
        self.max_num_seqs, self.max_batched_tokens, self.max_model_len = max_num_seqs, max_batched_tokens, max_model_len
        self.device = device
        self.model = Qwen3Model(model_path, device=device, quant=quant)
        cfg = self.model.cfg
        per_token = kv_bytes_per_token(cfg)
        if num_blocks is None:
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info()
            budget = free - int(activation_reserve_gb * 2 ** 30)
            num_blocks = max(16, budget // (per_token * block_size))
        self.kv = KVCache(cfg, num_blocks, block_size, device=device)
        # With CUDA graphs the last block is kept out of circulation: padded batch rows write their keys there.
        usable = num_blocks - 1 if cuda_graphs else num_blocks
        self.bm = BlockManager(usable, block_size, prefix_caching=prefix_caching)
        self.graphs = DecodeGraphs(self, dummy_block=num_blocks - 1) if cuda_graphs else None
        self.waiting, self.running = deque(), []
        self.stats = {'steps': 0, 'preemptions': 0, 'model_time': 0.0, 'tokens_computed': 0, 'batch_seqs': 0,
                      'graph_steps': 0}

    # ------------------------------------------------------------------ public API
    def info(self):
        return {'weights_gb': round(self.model.weight_bytes() / 2 ** 30, 2), 'kv_gb': round(self.kv.nbytes() / 2 ** 30, 2),
                'kv_tokens': self.kv.num_blocks * self.block_size, 'num_blocks': self.kv.num_blocks,
                'block_size': self.block_size, 'mode': self.mode, 'quant': self.model.quant, 'attn': self.attn,
                'cuda_graphs': self.graphs is not None, 'prefill_attn': self.prefill_attn, 'watermark': self.watermark,
                'prefix_caching': self.bm.prefix_caching}

    def add(self, prompt_ids, params=None):
        params = params or SamplingParams()
        seq = Seq(list(prompt_ids), params)
        if len(seq.prompt_ids) + params.max_tokens > self.max_model_len:
            raise ValueError(f'prompt plus max_tokens exceeds max_model_len {self.max_model_len}')
        if -(-(len(seq.prompt_ids) + params.max_tokens) // self.block_size) > self.kv.num_blocks:
            raise ValueError('request does not fit in the KV cache')
        self.waiting.append(seq)
        return seq

    def has_work(self):
        return bool(self.waiting or self.running)

    def generate(self, prompts, params=None):
        seqs = [self.add(p, params) for p in prompts]
        while self.has_work():
            self.step()
        return seqs

    # ------------------------------------------------------------------ scheduling
    def _preempt(self, seq):
        self.bm.release(seq)
        seq.num_computed = 0
        seq.status = 'waiting'
        seq.preempted += 1
        self.running.remove(seq)
        self.waiting.appendleft(seq)
        self.stats['preemptions'] += 1

    def _schedule(self):
        budget = self.max_batched_tokens
        sched = []
        admit = self.mode == 'continuous' or not self.running
        # 1. sequences already running, oldest first
        for seq in list(self.running):
            if seq.status != 'running' or budget == 0:
                continue
            n = min(len(seq.all_ids) - seq.num_computed, budget)
            while not self.bm.ensure(seq, seq.num_computed + n):
                victim = self.running[-1]
                self._preempt(victim)
                if victim is seq:
                    break
            if seq.status != 'running':
                continue
            sched.append((seq, n))
            budget -= n
        # 2. waiting sequences
        if admit:
            while self.waiting and len(self.running) < self.max_num_seqs:
                seq = self.waiting[0]
                self.bm.match_prefix(seq)
                remaining = len(seq.all_ids) - seq.num_computed
                if self.mode == 'continuous':
                    if budget == 0:
                        break
                    n = min(remaining, budget)
                    # Watermark: admit only if every running sequence could still grow by one block afterwards.
                    # Without it, new requests take the last free blocks and running ones get preempted next step.
                    need = self.bm.blocks_needed(seq, seq.num_computed + n)
                    if self.bm.num_free() - need < self.watermark * (len(self.running) + 1):
                        break
                    if not self.bm.ensure(seq, seq.num_computed + n):
                        break
                else:   # static: reserve the whole prompt now, prefill it within the budget over the next steps
                    if not self.bm.ensure(seq, len(seq.all_ids)):
                        break
                    n = min(remaining, budget)
                self.waiting.popleft()
                seq.status = 'running'
                self.running.append(seq)
                if n:
                    sched.append((seq, n))
                    budget -= n
        return sched

    # ------------------------------------------------------------------ batch building
    def _build(self, sched):
        bs = self.block_size
        ids, pos, slots = [], [], []
        dec, pre, logit_rows = [], [], []
        t = 0
        for seq, n in sched:
            s = seq.num_computed
            p = torch.arange(s, s + n)
            bt = torch.tensor(seq.blocks, dtype=torch.long)
            ids.append(torch.tensor(seq.all_ids[s:s + n], dtype=torch.long))
            pos.append(p)
            slots.append(bt[p // bs] * bs + p % bs)
            if n == 1:
                dec.append((t, seq, s + 1))
            else:
                pre.append((t, t + n, seq, s, n))
            if s + n == len(seq.all_ids):
                logit_rows.append((t + n - 1, seq))
            t += n
        dev = self.device
        input_ids = torch.cat(ids).to(dev, non_blocking=True)
        positions = torch.cat(pos).to(dev, non_blocking=True)
        meta = AttnMeta(slot_mapping=torch.cat(slots).to(dev, non_blocking=True), block_size=bs)
        if dec and self.attn == 'triton':
            lens = torch.tensor([d[2] for d in dec], dtype=torch.int32)
            nb = -(-int(lens.max()) // bs)
            bt = torch.zeros(len(dec), nb, dtype=torch.int32)
            for i, (_, seq, _) in enumerate(dec):
                b = seq.blocks[:nb]
                bt[i, :len(b)] = torch.tensor(b, dtype=torch.int32)
            meta.dec_block_tables, meta.dec_lens = bt.to(dev), lens.to(dev)
            meta.dec_q_idx = torch.tensor([d[0] for d in dec], device=dev)
        elif dec:
            lens = torch.tensor([d[2] for d in dec])
            lmax = int(lens.max())
            nb = -(-lmax // bs)
            bt = torch.zeros(len(dec), nb, dtype=torch.long)
            for i, (_, seq, _) in enumerate(dec):
                b = seq.blocks[:nb]
                bt[i, :len(b)] = torch.tensor(b, dtype=torch.long)
            bt, lens = bt.to(dev), lens.to(dev)
            ar = torch.arange(lmax, device=dev)
            meta.dec_kv_slots = bt[:, ar // bs] * bs + ar % bs
            meta.dec_mask = (ar[None, :] < lens[:, None])[None, :, None, :]     # [1, B, 1, L], True = attend
            meta.dec_q_idx = torch.tensor([d[0] for d in dec], device=dev)
        if pre and self.prefill_attn == 'varlen':
            q_idx, kv, cu_q, cu_k = [], [], [0], [0]
            for (a, b, seq, s, n) in pre:
                L = s + n
                p = torch.arange(L)
                bt = torch.tensor(seq.blocks, dtype=torch.long)
                q_idx.append(torch.arange(a, b))
                kv.append(bt[p // bs] * bs + p % bs)
                cu_q.append(cu_q[-1] + n)
                cu_k.append(cu_k[-1] + L)
            meta.pre_q_idx = torch.cat(q_idx).to(dev)
            meta.pre_kv_slots = torch.cat(kv).to(dev)
            meta.pre_cu_q = torch.tensor(cu_q, dtype=torch.int32, device=dev)
            meta.pre_cu_k = torch.tensor(cu_k, dtype=torch.int32, device=dev)
            meta.pre_max_q = max(p[4] for p in pre)
            meta.pre_max_k = max(p[3] + p[4] for p in pre)
            pre = []
        for (a, b, seq, s, n) in pre:
            L = s + n
            p = torch.arange(L)
            bt = torch.tensor(seq.blocks, dtype=torch.long)
            kv_slots = (bt[p // bs] * bs + p % bs).to(dev)
            mask = None
            if s > 0:
                qpos = torch.arange(s, L, device=dev)
                mask = (torch.arange(L, device=dev)[None, :] <= qpos[:, None])[None, None]
            meta.prefills.append((a, b, kv_slots, mask))
        rows = torch.tensor([r[0] for r in logit_rows], device=dev, dtype=torch.long)
        return input_ids, positions, meta, rows, [r[1] for r in logit_rows]

    # ------------------------------------------------------------------ sampling
    @staticmethod
    def _sample(logits, seqs):
        temps = torch.tensor([s.params.temperature for s in seqs], device=logits.device)
        out = logits.argmax(-1)
        hot = (temps > 0).nonzero().flatten()
        for i in hot.tolist():
            p = seqs[i].params
            lg = logits[i] / p.temperature
            if p.top_k:
                kth = torch.topk(lg, p.top_k).values[-1]
                lg = lg.masked_fill(lg < kth, float('-inf'))
            probs = torch.softmax(lg, -1)
            if p.top_p < 1.0:
                sp, si = probs.sort(descending=True)
                keep = sp.cumsum(-1) - sp < p.top_p
                probs = torch.zeros_like(probs).scatter(0, si[keep], sp[keep])
            out[i] = torch.multinomial(probs, 1)[0]
        return out.tolist()

    # ------------------------------------------------------------------ one step
    def step(self):
        sched = self._schedule()
        if not sched:
            return []
        t0 = time.perf_counter()
        if self.graphs is not None and self.graphs.fits(sched):
            logits = self.graphs.run(sched)
            # A one-token chunk can also be part of a prompt that is still being prefilled: only sequences whose
            # last known token is being computed get a new token.
            done = [i for i, (seq, _) in enumerate(sched) if seq.num_computed + 1 == len(seq.all_ids)]
            logits = logits[done] if len(done) < len(sched) else logits
            sample_seqs = [sched[i][0] for i in done]
            n_tokens = len(sched)
            self.stats['graph_steps'] += 1
        else:
            input_ids, positions, meta, rows, sample_seqs = self._build(sched)
            logits = self.model.forward_paged(input_ids, positions, self.kv, meta, rows)
            n_tokens = int(input_ids.numel())
        tokens = self._sample(logits, sample_seqs) if sample_seqs else []
        self.stats['model_time'] += time.perf_counter() - t0
        self.stats['steps'] += 1
        self.stats['tokens_computed'] += n_tokens
        self.stats['batch_seqs'] += len(sched)
        for seq, n in sched:
            seq.num_computed += n
            self.bm.register_full_blocks(seq)
        outs = []
        now = time.perf_counter()
        for seq, tok in zip(sample_seqs, tokens):
            seq.all_ids.append(tok)
            seq.out_ids.append(tok)
            if seq.first_token_time is None:
                seq.first_token_time = now
            p = seq.params
            reason = None
            if not p.ignore_eos and tok in p.stop_token_ids:
                reason = 'stop'
            elif len(seq.out_ids) >= p.max_tokens:
                reason = 'length'
            elif len(seq.all_ids) >= self.max_model_len:
                reason = 'length'
            if reason:
                seq.finish_reason, seq.status, seq.finish_time = reason, 'finished', now
                self.bm.release(seq)
                self.running.remove(seq)
            outs.append(StepOutput(seq, tok, reason is not None))
        return outs


class DecodeGraphs:
    """CUDA graphs for decode-only steps (every scheduled sequence adds exactly one token).

    A decode step launches several hundred small kernels; recording the whole forward pass once per batch size and
    replaying it removes the per-kernel launch cost. Inputs live in fixed buffers that are overwritten before each
    replay; a batch is padded up to the next recorded size, padded rows attend to one token in a reserved block and
    their outputs are ignored. Needs the Triton attention, whose work per sequence depends on a length read from
    memory, so one recording serves any context lengths.
    """
    BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128)

    def __init__(self, engine, dummy_block):
        assert engine.attn == 'triton', 'CUDA graphs need the Triton decode attention'
        self.eng = engine
        bs = engine.block_size
        self.dummy_block, self.bs = dummy_block, bs
        self.max_blocks = -(-engine.max_model_len // bs)
        self.buckets = [b for b in self.BUCKETS if b <= engine.max_num_seqs]
        dev = engine.device
        n = self.buckets[-1]
        self.input_ids = torch.zeros(n, dtype=torch.long, device=dev)
        self.positions = torch.zeros(n, dtype=torch.long, device=dev)
        self.slots = torch.full((n,), dummy_block * bs, dtype=torch.long, device=dev)
        self.tables = torch.full((n, self.max_blocks), dummy_block, dtype=torch.int32, device=dev)
        self.lens = torch.ones(n, dtype=torch.int32, device=dev)
        self.rows = torch.arange(n, device=dev)
        self.graphs, self.out = {}, {}
        pool = None
        model = engine.model
        for B in reversed(self.buckets):
            meta = AttnMeta(slot_mapping=self.slots[:B], dec_q_idx=self.rows[:B], dec_block_tables=self.tables[:B],
                            dec_lens=self.lens[:B], block_size=bs)
            args = (self.input_ids[:B], self.positions[:B], engine.kv, meta, self.rows[:B])
            for _ in range(2):                      # warm up: Triton compiles and autotunes outside the recording
                model.forward_paged(*args)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                self.out[B] = model.forward_paged(*args)
            pool = g.pool()
            self.graphs[B] = g
        torch.cuda.synchronize()

    def fits(self, sched):
        return all(n == 1 for _, n in sched) and len(sched) <= self.buckets[-1] and \
            all(len(seq.blocks) <= self.max_blocks for seq, _ in sched)

    def run(self, sched):
        B = len(sched)
        G = next(b for b in self.buckets if b >= B)
        bs = self.bs
        ids, pos, slots, lens = [], [], [], []
        tables = torch.full((G, self.max_blocks), self.dummy_block, dtype=torch.int32)
        for i, (seq, _) in enumerate(sched):
            p = seq.num_computed
            ids.append(seq.all_ids[p])
            pos.append(p)
            slots.append(seq.blocks[p // bs] * bs + p % bs)
            lens.append(p + 1)
            tables[i, :len(seq.blocks)] = torch.tensor(seq.blocks, dtype=torch.int32)
        pad = G - B
        ids += [0] * pad
        pos += [0] * pad
        slots += [self.dummy_block * bs] * pad
        lens += [1] * pad
        self.input_ids[:G].copy_(torch.tensor(ids), non_blocking=True)
        self.positions[:G].copy_(torch.tensor(pos), non_blocking=True)
        self.slots[:G].copy_(torch.tensor(slots), non_blocking=True)
        self.lens[:G].copy_(torch.tensor(lens, dtype=torch.int32), non_blocking=True)
        self.tables[:G].copy_(tables, non_blocking=True)
        self.graphs[G].replay()
        return self.out[G][:B]
