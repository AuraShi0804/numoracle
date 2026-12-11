"""Gated activations GEGLU (tanh approximation) and SwiGLU, forward and backward.

The tanh-GELU is composed from primitive rules exactly as Liger-Kernel / PyTorch evaluate it in fp32
(0.5 a (1 + tanh(sqrt(2/pi)(a + 0.044715 a^3)))), so every rounding of the kernel is modelled. The fused unary
rule `gelu_tanh` (rule 5, 4-ulp library error) is NOT used here: see tests/test_regressions.py::test_unary_gelu_tail.
"""
import math

from .. import shadow as no

C0 = math.sqrt(2 / math.pi)
C1 = 0.044715


def _gelu_parts(a, acc):
    a3 = no.mul(no.mul(a, a, out=acc), a, out=acc)
    arg = no.mul(no.add(a, no.mul(a3, C1, out=acc), out=acc), C0, out=acc)
    t = no.tanh(arg, out=acc)
    return t


def gelu_tanh_composed(a, acc="fp32"):
    """gelu(a) = 0.5 a (1 + tanh(C0 (a + C1 a^3))), every primitive rounded in acc."""
    t = _gelu_parts(a, acc)
    return no.mul(no.mul(a, 0.5, out=acc), no.add(t, 1.0, out=acc), out=acc)


def geglu_tanh(a, b, acc="fp32", out="bf16"):
    """c = gelu_tanh(a) * b in acc, then out."""
    return no.cast(no.mul(gelu_tanh_composed(a, acc), b, out=acc), out)


def geglu_tanh_bwd(a, b, g, acc="fp32", out="bf16"):
    """Liger GEGLU backward: t = tanh(C0 (a + C1 a^3)); db = g * 0.5 a (1 + t);
    da = g * b * (0.5 (1 + t) + 0.5 a (1 - t^2) C0 (1 + 3 C1 a^2)). Returns (da, db)."""
    t = _gelu_parts(a, acc)
    gelu = no.mul(no.mul(a, 0.5, out=acc), no.add(t, 1.0, out=acc), out=acc)
    db = no.cast(no.mul(g, gelu, out=acc), out)
    term1 = no.mul(no.add(t, 1.0, out=acc), 0.5, out=acc)
    one_m_t2 = no.sub(1.0, no.mul(t, t, out=acc), out=acc)
    poly = no.mul(no.add(no.mul(no.mul(a, a, out=acc), 3 * C1, out=acc), 1.0, out=acc), C0, out=acc)
    term2 = no.mul(no.mul(no.mul(a, 0.5, out=acc), one_m_t2, out=acc), poly, out=acc)
    da = no.cast(no.mul(no.mul(g, b, out=acc), no.add(term1, term2, out=acc), out=acc), out)
    return da, db


def swiglu(a, b, acc="fp32", out="bf16"):
    """c = silu(a) * b, silu(a) = a * sigmoid(a) in acc, then out."""
    s = no.sigmoid(a, out=acc)
    return no.cast(no.mul(no.mul(a, s, out=acc), b, out=acc), out)


def swiglu_bwd(a, b, g, acc="fp32", out="bf16"):
    """Liger SwiGLU backward: s = sigmoid(a); silu = a s; db = g silu; da = g b s (1 + a (1 - s)). Returns (da, db)."""
    s = no.sigmoid(a, out=acc)
    silu = no.mul(a, s, out=acc)
    db = no.cast(no.mul(g, silu, out=acc), out)
    inner = no.add(no.mul(a, no.sub(1.0, s, out=acc), out=acc), 1.0, out=acc)
    da = no.cast(no.mul(no.mul(no.mul(g, b, out=acc), s, out=acc), inner, out=acc), out)
    return da, db
