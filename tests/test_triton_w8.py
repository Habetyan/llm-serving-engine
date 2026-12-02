"""The Triton INT8 weight matmul against dequantize-then-matmul, and its speed against bf16 and PyTorch's int8 op.

Run: python -m tests.test_triton_w8
"""
import sys
import time

import torch
import torch.nn.functional as F

from engine.quant import quantize_weight
from engine.triton_w8 import w8_linear


def bench(fn, n=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def main():
    torch.manual_seed(0)
    ok = True
    for (N, K) in [(4096, 2048), (2048, 2048), (12288, 2048), (2048, 6144)]:   # Qwen3-1.7B layer shapes
        w = torch.randn(N, K, device='cuda') * 0.02
        q, s = quantize_weight(w, 8)
        s = s.to(torch.bfloat16)
        wd = (q.float() * s.float()[:, None]).to(torch.bfloat16)
        for M in (1, 16, 64, 512):
            x = torch.randn(M, K, device='cuda', dtype=torch.bfloat16)
            got = w8_linear(x, q, s).float()
            ref = F.linear(x, wd).float()
            rel = ((got - ref).abs().max() / ref.abs().max()).item()
            ok &= rel < 2e-2
            t_w8 = bench(lambda: w8_linear(x, q, s))
            t_bf = bench(lambda: F.linear(x, wd))
            t_pt = bench(lambda: torch._weight_int8pack_mm(x, q, s))
            print(f'N={N:5d} K={K:4d} M={M:3d}: rel err {rel:.4f} | triton int8 {t_w8:.3f} ms, bf16 {t_bf:.3f} ms, '
                  f'torch int8 {t_pt:.3f} ms')
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
