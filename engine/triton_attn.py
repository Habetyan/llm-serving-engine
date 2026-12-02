"""Paged decode attention in Triton: reads keys and values straight from the KV cache blocks.

One program per (sequence, KV head). It walks the sequence's block table in tiles of TILE tokens, scores the G query
heads that share this KV head against each tile, and keeps a running softmax (the "online softmax" of FlashAttention),
so the gathered copy of the whole context that the PyTorch version makes is never written.

The G query heads of a group are padded to 16 rows so tl.dot can use tensor cores; the padded rows are zeros and their
results are discarded.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_decode_kernel(q_ptr, k_ptr, v_ptr, bt_ptr, len_ptr, out_ptr, scale,
                         stride_qb, stride_qh, stride_kh, stride_ks, stride_btb, stride_ob, stride_oh,
                         G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, TILE: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    seq_len = tl.load(len_ptr + b)
    rows = tl.arange(0, GP)
    dims = tl.arange(0, D)
    row_ok = rows < G
    q = tl.load(q_ptr + b * stride_qb + (h * G + rows)[:, None] * stride_qh + dims[None, :],
                mask=row_ok[:, None], other=0.0)                                   # [GP, D]
    m_i = tl.full([GP], float('-inf'), dtype=tl.float32)
    l_i = tl.zeros([GP], dtype=tl.float32)
    acc = tl.zeros([GP, D], dtype=tl.float32)
    toks = tl.arange(0, TILE)
    for start in range(0, seq_len, TILE):
        t = start + toks
        t_ok = t < seq_len
        blk = tl.load(bt_ptr + b * stride_btb + t // BS, mask=t_ok, other=0)
        slot = blk * BS + t % BS
        kv_off = h * stride_kh + slot[:, None] * stride_ks + dims[None, :]
        k = tl.load(k_ptr + kv_off, mask=t_ok[:, None], other=0.0)               # [TILE, D]
        v = tl.load(v_ptr + kv_off, mask=t_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale                                         # [GP, TILE]
        s = tl.where(t_ok[None, :], s, float('-inf'))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(out_ptr + b * stride_ob + (h * G + rows)[:, None] * stride_oh + dims[None, :],
             out.to(out_ptr.dtype.element_ty), mask=row_ok[:, None])


def paged_decode_attention(q, k_cache, v_cache, block_tables, seq_lens, block_size, tile=64):
    """q [B, Hq, D] (one token per sequence); k_cache, v_cache [Hkv, num_slots, D]; block_tables [B, max_blocks]
    int32; seq_lens [B] int32 (number of cached tokens to attend to, including the current one)."""
    B, Hq, D = q.shape
    Hkv = k_cache.shape[0]
    G = Hq // Hkv
    q = q.contiguous()
    out = torch.empty_like(q)
    _paged_decode_kernel[(B, Hkv)](
        q, k_cache, v_cache, block_tables, seq_lens, out, 1.0 / math.sqrt(D),
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), block_tables.stride(0),
        out.stride(0), out.stride(1),
        G=G, GP=max(16, triton.next_power_of_2(G)), D=D, BS=block_size, TILE=tile, num_warps=4)
    return out
