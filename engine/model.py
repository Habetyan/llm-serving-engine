"""Qwen3 decoder written from scratch: weights loaded straight from the safetensors files.

Two ways to run it:
  forward_paged  packed tokens from many sequences, keys and values read and written through a paged KV cache
                 (used by the serving engine)
  forward_dense  a padded batch with no cache (used for perplexity and for checking against transformers)
"""
import glob
import json
import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .quant import QuantLinear, quantize_weight
from .triton_attn import paged_decode_attention

try:
    from torch.nn.attention.varlen import varlen_attn
except ImportError:          # older PyTorch: only the per-sequence prefill path
    varlen_attn = None


@dataclass
class Qwen3Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    max_position_embeddings: int

    @classmethod
    def from_dir(cls, path):
        d = json.load(open(os.path.join(path, 'config.json')))
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def rms_norm(x, weight, eps):
    # Same arithmetic as transformers' Qwen3RMSNorm: normalize in float32, scale in the input dtype.
    dtype = x.dtype
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return weight * x32.to(dtype)


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(q, k, c, s):
    return q * c + rotate_half(q) * s, k * c + rotate_half(k) * s


def silu_mul(gu):
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


# Optional fusion of the element-wise pieces with torch.compile (set_compile(True), the server's --compile, or
# QWEN_COMPILE=1). Each becomes one kernel instead of several: decode steps 7-12% faster. The fused kernels keep
# intermediates in float32 instead of rounding to bf16 between operations, so logits differ from transformers by bf16
# rounding noise; against a float32 run of the model, compiled bf16 is as close as eager bf16 (notes.md).
_rms_norm_eager, _apply_rope_eager, _silu_mul_eager = rms_norm, apply_rope, silu_mul
_compiled = None


def set_compile(on):
    global rms_norm, apply_rope, silu_mul, _compiled
    if on and _compiled is None:
        _compiled = tuple(torch.compile(f, dynamic=True, fullgraph=True)
                          for f in (_rms_norm_eager, _apply_rope_eager, _silu_mul_eager))
    rms_norm, apply_rope, silu_mul = _compiled if on else (_rms_norm_eager, _apply_rope_eager, _silu_mul_eager)


set_compile(os.environ.get('QWEN_COMPILE') == '1')


class Rope:
    def __init__(self, head_dim, theta, device):
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device=device).float() / head_dim))

    def cos_sin(self, positions, dtype):
        freqs = positions.float()[:, None] * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


class Linear:
    """A bf16 linear layer; replaced by QuantLinear when weights are quantized."""

    def __init__(self, weight):
        self.weight = weight

    def __call__(self, x):
        return F.linear(x, self.weight)

    def nbytes(self):
        return self.weight.numel() * self.weight.element_size()


class Layer:
    pass


class Qwen3Model:
    def __init__(self, path, device='cuda', dtype=torch.bfloat16, quant=None):
        """quant: None, 'int8' (weight-only, per output channel, real int8 storage),
        or 'fake-int8' / 'fake-int4-g128' / 'fake-int3-g128' (quantize then dequantize back to bf16; same quality
        as a real kernel would give, used to measure accuracy only)."""
        self.cfg = cfg = Qwen3Config.from_dir(path)
        self.device, self.dtype, self.quant = device, dtype, quant
        tensors = {}
        for f in sorted(glob.glob(os.path.join(path, '*.safetensors'))):
            with safe_open(f, framework='pt', device='cpu') as s:
                for k in s.keys():
                    tensors[k] = s.get_tensor(k)

        def W(name):
            return tensors.pop(name).to(device=device, dtype=dtype)

        def lin(*names):
            w = torch.cat([tensors.pop(n) for n in names], dim=0)   # fused projections share one matmul
            if quant is None:
                return Linear(w.to(device=device, dtype=dtype))
            return QuantLinear.from_weight(w.to(device=device, dtype=torch.float32), quant, dtype)

        self.embed = W('model.embed_tokens.weight')
        self.layers = []
        for i in range(cfg.num_hidden_layers):
            p = f'model.layers.{i}.'
            L = Layer()
            L.in_norm = W(p + 'input_layernorm.weight')
            L.post_norm = W(p + 'post_attention_layernorm.weight')
            L.q_norm = W(p + 'self_attn.q_norm.weight')
            L.k_norm = W(p + 'self_attn.k_norm.weight')
            L.qkv = lin(p + 'self_attn.q_proj.weight', p + 'self_attn.k_proj.weight', p + 'self_attn.v_proj.weight')
            L.o = lin(p + 'self_attn.o_proj.weight')
            L.gate_up = lin(p + 'mlp.gate_proj.weight', p + 'mlp.up_proj.weight')
            L.down = lin(p + 'mlp.down_proj.weight')
            self.layers.append(L)
        self.norm = W('model.norm.weight')
        if cfg.tie_word_embeddings or 'lm_head.weight' not in tensors:
            self.lm_head = self.embed
        else:
            self.lm_head = W('lm_head.weight')
        self.rope = Rope(cfg.head_dim, cfg.rope_theta, device)
        torch.cuda.synchronize()

    def weight_bytes(self):
        n = self.embed.numel() * 2 + (0 if self.lm_head is self.embed else self.lm_head.numel() * 2)
        for L in self.layers:
            n += sum(x.nbytes() for x in (L.qkv, L.o, L.gate_up, L.down))
            n += 2 * (L.in_norm.numel() + L.post_norm.numel() + L.q_norm.numel() + L.k_norm.numel())
        return n

    # ------------------------------------------------------------------ shared pieces
    def _qkv(self, L, h, cos, sin):
        cfg = self.cfg
        T = h.shape[0]
        nq, nk = cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim
        q, k, v = L.qkv(h).split([nq, nk, nk], dim=-1)
        q = q.reshape(T, cfg.num_attention_heads, cfg.head_dim)
        k = k.reshape(T, cfg.num_key_value_heads, cfg.head_dim)
        v = v.reshape(T, cfg.num_key_value_heads, cfg.head_dim)
        q = rms_norm(q, L.q_norm, cfg.rms_norm_eps)
        k = rms_norm(k, L.k_norm, cfg.rms_norm_eps)
        c, s = cos[:, None, :], sin[:, None, :]
        q, k = apply_rope(q, k, c, s)
        return q, k, v

    def _mlp(self, L, h):
        return L.down(silu_mul(L.gate_up(h)))

    # ------------------------------------------------------------------ serving path
    @torch.inference_mode()
    def forward_paged(self, input_ids, positions, kv, meta, logits_indices):
        """input_ids, positions: [T] packed tokens of all scheduled sequences.
        kv: KVCache. meta: AttnMeta built once per step. logits_indices: rows whose next-token logits are needed."""
        cfg = self.cfg
        x = self.embed[input_ids]
        cos, sin = self.rope.cos_sin(positions, x.dtype)
        T = x.shape[0]
        for li, L in enumerate(self.layers):
            h = rms_norm(x, L.in_norm, cfg.rms_norm_eps)
            q, k, v = self._qkv(L, h, cos, sin)
            kc, vc = kv.k[li], kv.v[li]           # [Hkv, num_slots, D]
            kc[:, meta.slot_mapping] = k.transpose(0, 1)
            vc[:, meta.slot_mapping] = v.transpose(0, 1)
            out = torch.empty(T, cfg.num_attention_heads, cfg.head_dim, dtype=x.dtype, device=x.device)
            if meta.dec_block_tables is not None:
                out[meta.dec_q_idx] = paged_decode_attention(q[meta.dec_q_idx], kc, vc, meta.dec_block_tables,
                                                             meta.dec_lens, meta.block_size)
            elif meta.dec_q_idx is not None:
                out[meta.dec_q_idx] = self._decode_attn(q[meta.dec_q_idx], kc, vc, meta)
            G = cfg.num_attention_heads // cfg.num_key_value_heads
            if meta.pre_q_idx is not None:
                # One FlashAttention call for every prompt chunk in the step. Causal masking with fewer queries than
                # keys is aligned to the end, so a chunk's queries see the cached prefix and their own past.
                kp = kc[:, meta.pre_kv_slots].transpose(0, 1)                 # [Tk, Hkv, D]
                vp = vc[:, meta.pre_kv_slots].transpose(0, 1)
                out[meta.pre_q_idx] = varlen_attn(q[meta.pre_q_idx], kp, vp, meta.pre_cu_q, meta.pre_cu_k,
                                                  meta.pre_max_q, meta.pre_max_k, window_size=(-1, 0))
            for (s, e, slots, mask) in meta.prefills:
                qp = q[s:e].transpose(0, 1).unsqueeze(0)                                   # [1, Hq, n, D]
                kp = kc[:, slots].repeat_interleave(G, dim=0).unsqueeze(0)    # [1, Hq, L, D]
                vp = vc[:, slots].repeat_interleave(G, dim=0).unsqueeze(0)
                # Heads expanded explicitly: with enable_gqa PyTorch only has its slow reference kernel.
                if mask is None:
                    op = F.scaled_dot_product_attention(qp, kp, vp, is_causal=True)
                else:
                    op = F.scaled_dot_product_attention(qp, kp, vp, attn_mask=mask)
                out[s:e] = op.squeeze(0).transpose(0, 1)
            x = x + L.o(out.view(T, -1))
            x = x + self._mlp(L, rms_norm(x, L.post_norm, cfg.rms_norm_eps))
        h = rms_norm(x[logits_indices], self.norm, cfg.rms_norm_eps)
        return F.linear(h, self.lm_head).float()

    def _decode_attn(self, q, kc, vc, meta):
        """One query token per sequence against its cached keys, in bf16 matmuls with grouped heads.
        q [B, Hq, D]; the cache is head-major, so the gather gives [Hkv, B, L, D] directly."""
        cfg = self.cfg
        B, D, Hkv = q.shape[0], cfg.head_dim, cfg.num_key_value_heads
        G = cfg.num_attention_heads // Hkv
        L = meta.dec_kv_slots.shape[1]
        flat = meta.dec_kv_slots.reshape(-1)
        k = kc.index_select(1, flat).view(Hkv, B, L, D)
        v = vc.index_select(1, flat).view(Hkv, B, L, D)
        qg = q.view(B, Hkv, G, D).transpose(0, 1)                     # [Hkv, B, G, D]
        scores = torch.matmul(qg, k.transpose(-1, -2)).float()       # [Hkv, B, G, L]
        scores.mul_(1.0 / math.sqrt(D)).masked_fill_(~meta.dec_mask, float('-inf'))
        probs = torch.softmax(scores, dim=-1).to(q.dtype)
        o = torch.matmul(probs, v)                                    # [Hkv, B, G, D]
        return o.transpose(0, 1).reshape(B, Hkv * G, D)

    # ------------------------------------------------------------------ dense path (no cache)
    @torch.inference_mode()
    def forward_dense(self, input_ids, attention_mask=None, return_hidden=False):
        """input_ids [B, L] (right-padded), attention_mask [B, L] with 1 for real tokens. Returns logits [B, L, V],
        or the final normalized hidden states [B, L, H] when return_hidden (to compute logits in chunks)."""
        cfg = self.cfg
        B, Ln = input_ids.shape
        x = self.embed[input_ids]
        pos = torch.arange(Ln, device=input_ids.device)
        cos, sin = self.rope.cos_sin(pos, x.dtype)
        if attention_mask is None:
            mask = None
        else:
            causal = torch.ones(Ln, Ln, dtype=torch.bool, device=input_ids.device).tril()
            mask = causal[None, None] & attention_mask.bool()[:, None, None, :]
        for L in self.layers:
            h = rms_norm(x, L.in_norm, cfg.rms_norm_eps).view(B * Ln, -1)
            cc, ss = cos.repeat(B, 1), sin.repeat(B, 1)
            q, k, v = self._qkv(L, h, cc, ss)
            q = q.view(B, Ln, -1, cfg.head_dim).transpose(1, 2)
            k = k.view(B, Ln, -1, cfg.head_dim).transpose(1, 2)
            v = v.view(B, Ln, -1, cfg.head_dim).transpose(1, 2)
            if mask is None:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            else:
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
            o = o.transpose(1, 2).reshape(B * Ln, -1)
            x = x + L.o(o).view(B, Ln, -1)
            x = x + self._mlp(L, rms_norm(x, L.post_norm, cfg.rms_norm_eps))
        h = rms_norm(x, self.norm, cfg.rms_norm_eps)
        if return_hidden:
            return h
        return F.linear(h, self.lm_head).float()


def kv_bytes_per_token(cfg, dtype=torch.bfloat16):
    return cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim * torch.finfo(dtype).bits // 8
