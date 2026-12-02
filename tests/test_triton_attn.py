"""The Triton paged decode kernel against a plain PyTorch reference on random caches.

Run: python -m tests.test_triton_attn
"""
import math
import random
import sys

import torch

from engine.triton_attn import paged_decode_attention


def reference(q, kc, vc, tables, lens, bs):
    B, Hq, D = q.shape
    Hkv = kc.shape[0]
    G = Hq // Hkv
    out = torch.empty_like(q)
    for b in range(B):
        L = int(lens[b])
        pos = torch.arange(L, device=q.device)
        slots = tables[b, pos // bs].long() * bs + pos % bs
        k = kc[:, slots].float()                       # [Hkv, L, D]
        v = vc[:, slots].float()
        qq = q[b].float().view(Hkv, G, D)
        p = torch.softmax(qq @ k.transpose(1, 2) / math.sqrt(D), -1)
        out[b] = (p @ v).reshape(Hq, D).to(q.dtype)
    return out


def main():
    torch.manual_seed(0)
    random.seed(0)
    bs, Hq, Hkv, D, nblocks = 16, 16, 8, 128, 600
    kc = torch.randn(Hkv, nblocks * bs, D, device='cuda', dtype=torch.bfloat16)
    vc = torch.randn(Hkv, nblocks * bs, D, device='cuda', dtype=torch.bfloat16)
    worst = 0.0
    for B, maxlen in [(1, 1), (3, 17), (8, 200), (32, 1000), (64, 2048)]:
        lens = torch.tensor([random.randint(1, maxlen) for _ in range(B)], device='cuda', dtype=torch.int32)
        nb = -(-int(lens.max()) // bs)
        perm = torch.randint(0, nblocks, (B, nb), device='cuda', dtype=torch.int32)   # blocks may repeat; reads only
        q = torch.randn(B, Hq, D, device='cuda', dtype=torch.bfloat16)
        got = paged_decode_attention(q, kc, vc, perm, lens, bs)
        ref = reference(q, kc, vc, perm, lens, bs)
        err = (got.float() - ref.float()).abs().max().item()
        worst = max(worst, err)
        print(f'B={B:3d} max len {maxlen:5d}: max |diff| {err:.4f}')
    ok = worst < 2e-2
    print('PASS' if ok else 'FAIL', f'(worst {worst:.4f})')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
