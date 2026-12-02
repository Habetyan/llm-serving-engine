"""Weight-only quantization by round-to-nearest (RTN), symmetric.

'int8'            real int8 storage, one scale per output channel; halves weight memory.
'fake-int8'       same rounding, dequantized back to bf16 (quality measurement only).
'fake-int4-g128'  4-bit, one scale per 128 input weights, dequantized back to bf16.
'fake-int3-g128'  3-bit, same grouping.
'fp8'             FP8 e4m3 weights and activations, per-tensor scales; the matmul itself runs in FP8.

RTN is the simplest method; GPTQ or AWQ would lose less quality. The point here is to compare languages under the
same method, not to find the best quantizer.
"""
import re

import torch
import torch.nn.functional as F

from .triton_w8 import w8_linear

FP8_MAX = 448.0


def quantize_weight(w, bits, group=None):
    """w: float32 [out, in]. Returns (q int8 [out, in], scale float32 [out] or [out, in // group])."""
    qmax = 2 ** (bits - 1) - 1
    if group is None:
        scale = w.abs().amax(dim=1).clamp(min=1e-8) / qmax
        q = torch.round(w / scale[:, None]).clamp(-qmax, qmax).to(torch.int8)
        return q, scale
    out, inp = w.shape
    assert inp % group == 0, (inp, group)
    wg = w.view(out, inp // group, group)
    scale = wg.abs().amax(dim=2).clamp(min=1e-8) / qmax
    q = torch.round(wg / scale[..., None]).clamp(-qmax, qmax).to(torch.int8).view(out, inp)
    return q, scale


def dequantize(q, scale, group=None):
    if group is None:
        return q.float() * scale[:, None]
    out, inp = q.shape
    return (q.float().view(out, inp // group, group) * scale[..., None]).view(out, inp)


def _has_int8pack_cuda():
    try:
        x = torch.randn(4, 64, device='cuda', dtype=torch.bfloat16)
        w = torch.randint(-127, 127, (32, 64), device='cuda', dtype=torch.int8)
        s = torch.rand(32, device='cuda', dtype=torch.bfloat16)
        y = torch._weight_int8pack_mm(x, w, s)
        ref = F.linear(x, w.to(torch.bfloat16) * s[:, None])
        return bool(torch.allclose(y.float(), ref.float(), atol=1e-1, rtol=2e-2))
    except Exception:
        return False


_INT8PACK = None


class QuantLinear:
    def __init__(self, kind, dtype):
        self.kind, self.dtype = kind, dtype

    @classmethod
    def from_weight(cls, w32, kind, dtype):
        global _INT8PACK
        self = cls(kind, dtype)
        if kind == 'fp8':
            # FP8 (e4m3) weights and activations, one scale per tensor: the weight scale is fixed at load, the
            # activation scale is computed from each input on the GPU. The matmul itself runs in FP8.
            self.w_scale = (w32.abs().max().clamp(min=1e-12) / FP8_MAX).float()
            self.qweight = (w32 / self.w_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
            self.qweight_t = self.qweight.t()
            self.weight = None
            return self
        m = re.fullmatch(r'(fake-)?int(\d)(?:-g(\d+))?', kind)
        if not m:
            raise ValueError(kind)
        fake, bits, group = bool(m.group(1)), int(m.group(2)), (int(m.group(3)) if m.group(3) else None)
        q, scale = quantize_weight(w32, bits, group)
        if fake:
            self.weight = dequantize(q, scale, group).to(dtype)
            self.qweight = None
        else:
            if bits != 8 or group is not None:
                raise ValueError('real storage is implemented for per-channel int8 only')
            self.qweight, self.scale, self.weight = q.contiguous(), scale.to(dtype), None
        return self

    def __call__(self, x):
        if self.qweight is None:
            return F.linear(x, self.weight)
        if self.kind == 'fp8':
            shape = x.shape
            x2 = x.reshape(-1, shape[-1])
            x_scale = (x2.abs().max().float().clamp(min=1e-12) / FP8_MAX)
            xq = (x2.float() / x_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
            y = torch._scaled_mm(xq, self.qweight_t, scale_a=x_scale, scale_b=self.w_scale, out_dtype=self.dtype)
            return y.view(*shape[:-1], -1)
        # Triton kernel: int8 weights converted inside the kernel. PyTorch's _weight_int8pack_mm also works on CUDA
        # but measured 3x slower than bf16 in the first benchmark (see notes.md).
        return w8_linear(x, self.qweight, self.scale)

    def nbytes(self):
        if self.qweight is None:
            return self.weight.numel() * self.weight.element_size()
        if self.kind == 'fp8':
            return self.qweight.numel()
        return self.qweight.numel() + self.scale.numel() * self.scale.element_size()
