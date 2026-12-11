"""Rotary position embedding (rotate-half convention)."""
from .. import shadow as no


def rotate_half(x):
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return no.cat([no.mul(x2, -1.0, out=None), x1], -1)


def rope(x, cos, sin, acc="fp32", out="bf16"):
    """y = x * cos + rotate_half(x) * sin in acc, then out (cos/sin are the exact table values the kernel uses)."""
    return no.cast(no.add(no.mul(x, cos, out=acc), no.mul(rotate_half(x), sin, out=acc), out=acc), out)
