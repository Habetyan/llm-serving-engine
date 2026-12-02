"""Weight-only INT8 matmul in Triton: Y = X @ (Wq * scale)^T with Wq int8 [N, K], one scale per output channel.

Decoding a small batch is limited by how fast the weights can be read from memory, not by arithmetic. The weights are
read as int8 (half the bytes of bf16) and converted to bf16 inside the kernel, just before the tensor-core dot
product; the per-channel scale is applied once to the fp32 accumulator at the end.
"""
import torch
import triton
import triton.language as tl


def _configs():
    out = []
    for bm in (16, 32, 64):
        for bn in (64, 128):
            for bk in (64, 128):
                for w in (4, 8):
                    out.append(triton.Config({'BM': bm, 'BN': bn, 'BK': bk}, num_warps=w, num_stages=3))
    return out


@triton.autotune(configs=_configs(), key=['M_BUCKET', 'N', 'K'])
@triton.jit
def _w8_matmul(x_ptr, w_ptr, s_ptr, y_ptr, M, N, K, M_BUCKET,
               stride_xm, stride_wn, stride_ym,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + rk
        x = tl.load(x_ptr + rm[:, None] * stride_xm + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
        w = tl.load(w_ptr + rn[None, :] * stride_wn + kk[:, None], mask=(rn[None, :] < N) & (kk[:, None] < K), other=0)
        acc += tl.dot(x, w.to(tl.bfloat16))
    s = tl.load(s_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)
    acc = acc * s[None, :]
    tl.store(y_ptr + rm[:, None] * stride_ym + rn[None, :], acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def w8_linear(x, wq, scale):
    """x [..., K] bf16; wq [N, K] int8 contiguous; scale [N]."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    M, K = x2.shape
    N = wq.shape[0]
    y = torch.empty(M, N, device=x.device, dtype=torch.bfloat16)
    bucket = 16 if M <= 16 else 32 if M <= 32 else 64 if M <= 64 else 128 if M <= 128 else 4096
    grid = lambda meta: (triton.cdiv(M, meta['BM']), triton.cdiv(N, meta['BN']))  # noqa: E731
    _w8_matmul[grid](x2, wq, scale, y, M, N, K, bucket, x2.stride(0), wq.stride(0), y.stride(0))
    return y.view(*shape[:-1], N)
