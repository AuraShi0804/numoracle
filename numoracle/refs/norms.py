"""Normalization references: RMSNorm, LayerNorm (two-pass), fused RMSNorm + dynamic per-token FP8 quantization."""
import torch

from .. import formats as fm
from .. import shadow as no
from ..quant import quant_fp8


def rmsnorm(x, w, eps=1e-6, acc="fp32", out="bf16"):
    """y = x * rsqrt(mean(x^2) + eps) * w; all intermediates in acc, one final cast to out."""
    ms = no.mean(no.mul(x, x, out=acc), -1, keepdim=True, acc=acc, out=acc)
    r = no.rsqrt(no.add(ms, eps, out=acc), out=acc)
    return no.cast(no.mul(no.mul(x, r, out=acc), w, out=acc), out)


def layernorm(x, w, b, eps=1e-5, acc="fp32", out="bf16"):
    """Two-pass LayerNorm: mu = mean(x), d = x - mu, var = mean(d^2), y = d * rsqrt(var + eps) * w + b, then out."""
    mu = no.mean(x, -1, keepdim=True, acc=acc, out=acc)
    d = no.sub(x, mu, out=acc)
    var = no.mean(no.mul(d, d, out=acc), -1, keepdim=True, acc=acc, out=acc)
    r = no.rsqrt(no.add(var, eps, out=acc), out=acc)
    return no.cast(no.add(no.mul(no.mul(d, r, out=acc), w, out=acc), b, out=acc), out)


def rmsnorm_fp8_quant(x, w, eps=1e-6, acc="fp32", fmt="e4m3"):
    """Fused RMSNorm + dynamic per-token FP8: y = rmsnorm in fp32, z = bf16(y), s = amax_row(|z|)/448 (fp32),
    codes = RN_fp8(z / s). Returns dict with
      y_pre:  shadow of y (fp32),
      z:      parity-mode (semantic) bf16 cast of y, with flip probabilities (rule 12),
      codes, scales: reference codes / scales computed from the exact values,
      deq:    accuracy-mode shadow of the dequantized output (quant_fp8 per row of bf16(y))."""
    f = fm.get(fmt)
    y = no.mul(no.mul(x, no.rsqrt(no.add(no.mean(no.mul(x, x, out=acc), -1, keepdim=True, acc=acc, out=acc), eps, out=acc),
                                     out=acc), out=acc), w, out=acc)
    z = no.cast(y, "bf16", semantic=True)
    amax = z.v.abs().amax(-1, keepdim=True)
    s = fm.rn(amax.clamp_min(1e-12) / f.max, fm.FP32)
    codes = fm.rn(fm.rn(z.v / s, fm.FP32).clamp(-f.max, f.max), f)
    deq = quant_fp8(no.cast(y, "bf16"), fmt, "row", out=None)
    return dict(y_pre=y, z=z, codes=codes, scales=s, deq=deq)
