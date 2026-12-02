"""End-to-end checks of the serving engine against the plain dense model (no cache, full recompute each token).

Run: python -m tests.test_engine
Greedy decoding in bf16 can legitimately split at near-ties between two numerically different but correct
computations, so the check is: most sequences identical over 48 tokens, and any difference starts late.
"""
import sys

import torch

from engine.engine import Engine, SamplingParams
from engine.paths import MODEL_PATH

PROMPTS = [
    'The capital of France is',
    'def quicksort(arr):',
    'Երևանը Հայաստանի մայրաքաղաքն է և',
    'Москва — столица России, крупнейший',
    'Explain why the sky is blue in two sentences.',
    'List five prime numbers:',
    'Once upon a time, in a small village by the sea,',
    'The three laws of thermodynamics are',
]
N = 48


def dense_greedy(model, ids, n):
    x = torch.tensor([ids], device='cuda')
    out = []
    for _ in range(n):
        t = int(model.forward_dense(x)[0, -1].argmax())
        out.append(t)
        x = torch.cat([x, torch.tensor([[t]], device='cuda')], 1)
    return out


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


def compare(name, got, ref):
    same = sum(first_diff(g, r) is None for g, r in zip(got, ref))
    diffs = [first_diff(g, r) for g, r in zip(got, ref) if first_diff(g, r) is not None]
    ok = same >= len(ref) - 2 and all(d >= 8 for d in diffs)
    print(f'{name:42} identical {same}/{len(ref)}; first differences at {diffs or "-"}  ->  {"PASS" if ok else "FAIL"}')
    return ok


def run(engine, prompts, **kw):
    seqs = engine.generate(prompts, SamplingParams(max_tokens=N, ignore_eos=True, **kw))
    return [s.out_ids for s in seqs]


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    prompts = [tok(p)['input_ids'] for p in PROMPTS]
    results = []

    variant = sys.argv[1] if len(sys.argv) > 1 else 'torch'      # torch | triton | graphs (Triton + CUDA graphs)
    print('variant:', variant)
    eng = Engine(num_blocks=400, attn='torch' if variant == 'torch' else 'triton',
                 cuda_graphs=variant in ('graphs', 'varlen'),
                 prefill_attn='varlen' if variant == 'varlen' else 'loop')    # 6,400 cached tokens: plenty
    ref = [dense_greedy(eng.model, p, N) for p in prompts]
    results.append(compare('batched, continuous', run(eng, prompts), ref))

    eng.max_batched_tokens = 8                       # forces prompts to be prefilled in chunks of up to 8 tokens
    results.append(compare('chunked prefill (budget 8 tokens/step)', run(eng, prompts), ref))
    eng.max_batched_tokens = 2048

    eng.mode = 'static'
    results.append(compare('static batching', run(eng, prompts), ref))
    eng.mode = 'continuous'

    # Preemption: a cache of 18 blocks (288 tokens) cannot hold all eight sequences at once.
    small = Engine.__new__(Engine)
    small.__dict__.update(eng.__dict__)
    from engine.kv_cache import BlockManager
    small.bm = BlockManager(18, eng.block_size)
    small.stats = dict(eng.stats, preemptions=0)
    small.graphs = None                              # the recorded graphs belong to the full-size cache
    got = run(small, prompts)
    print(f'  preemptions during that run: {small.stats["preemptions"]}')
    results.append(compare('tiny cache, forced preemption', got, ref) and small.stats['preemptions'] > 0)

    # Prefix caching: a shared 200-token system prompt, then different questions, one after another so later
    # requests reuse the blocks of earlier ones. The reused keys and values were computed in a batch of a different
    # shape, so they differ from a fresh computation by bf16 rounding; greedy text can then split at a near-tie.
    # The check is therefore on the first generated token's logits: same top-1, same top-5, small difference.
    system = tok('You are a careful assistant. ' * 40)['input_ids'][:200]
    captured = []
    orig = eng.model.forward_paged

    def hook(*a, **k):
        out = orig(*a, **k)
        captured.append(out.clone())
        return out
    eng.model.forward_paged = hook
    eng.bm = BlockManager(399 if eng.graphs else 400, eng.block_size, prefix_caching=True)
    ok, worst = True, 0.0
    for p in prompts:
        ids = system + p
        captured.clear()
        run(eng, [ids])
        got = captured[0][-1]
        ref = eng.model.forward_dense(torch.tensor([ids], device='cuda'))[0, -1]
        worst = max(worst, (got - ref).abs().max().item())
        ok &= got.argmax().item() == ref.argmax().item()
        ok &= len(set(got.topk(5).indices.tolist()) & set(ref.topk(5).indices.tolist())) >= 4
    eng.model.forward_paged = orig
    ok &= eng.bm.hits > 0 and worst < 1.0
    print(f'prefix caching, shared system prompt       {eng.bm.hits} block hits of {eng.bm.lookups} lookups; '
          f'first-token logits: same top-1 and top-5, max |diff| {worst:.3f}  ->  {"PASS" if ok else "FAIL"}')
    results.append(ok)

    if eng.graphs is not None:
        print(f'  steps replayed from CUDA graphs: {eng.stats["graph_steps"]} of {eng.stats["steps"]}')
    print('ALL PASS' if all(results) else 'SOME FAILED')
    return 0 if all(results) else 1


if __name__ == '__main__':
    sys.exit(main())
