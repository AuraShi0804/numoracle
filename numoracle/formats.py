"""Number formats: unit roundoff, subnormal floor, ulp, RN-even and RZ emulation (all in float64).

A format with precision p (implicit bit included) and minimum normal exponent emin represents
x = m * 2^(e - p + 1) with integer |m| < 2^p and e >= emin. Every function here works on float64
tensors and is exact as long as the float64 input is exact (all scalings are by powers of two).
"""
import math
from dataclasses import dataclass

import torch

F64 = torch.float64


@dataclass(frozen=True)
class Format:
    name: str
    p: int                      # precision in bits, implicit bit included
    emin: int                   # exponent of the smallest normal number
    max: float                  # largest finite value
    has_inf: bool
    has_nan: bool
    saturate: bool = False      # RN overflow saturates to +-max instead of inf/nan
    torch_dtype: object = None

    @property
    def u(self):
        """Unit roundoff u = 2^-p."""
        return 2.0 ** -self.p

    @property
    def sub_step(self):
        """Spacing of subnormals, 2^(emin - p + 1)."""
        return 2.0 ** (self.emin - self.p + 1)

    @property
    def eta(self):
        """Subnormal floor eta = half the smallest subnormal step."""
        return self.sub_step / 2

    @property
    def min_normal(self):
        return 2.0 ** self.emin

    def __repr__(self):
        return f"Format({self.name})"


_F = {}


def _reg(f, *aliases):
    for n in (f.name,) + aliases:
        _F[n] = f
    if f.torch_dtype is not None:
        _F[f.torch_dtype] = f
    return f


BF16 = _reg(Format("bf16", 8, -126, (2 - 2 ** -7) * 2.0 ** 127, True, True, torch_dtype=torch.bfloat16), "bfloat16")
FP16 = _reg(Format("fp16", 11, -14, 65504.0, True, True, torch_dtype=torch.float16), "float16", "half")
FP32 = _reg(Format("fp32", 24, -126, (2 - 2 ** -23) * 2.0 ** 127, True, True, torch_dtype=torch.float32), "float32")
FP64 = _reg(Format("fp64", 53, -1022, float.fromhex("0x1.fffffffffffffp+1023"), True, True, torch_dtype=torch.float64), "float64")
TF32 = _reg(Format("tf32", 11, -126, (2 - 2 ** -10) * 2.0 ** 127, True, True))
E4M3 = _reg(Format("e4m3", 4, -6, 448.0, False, True, saturate=True, torch_dtype=torch.float8_e4m3fn), "e4m3fn", "fp8")
E5M2 = _reg(Format("e5m2", 3, -14, 57344.0, True, True, torch_dtype=torch.float8_e5m2))
E2M1 = _reg(Format("e2m1", 2, 0, 6.0, False, False, saturate=True), "fp4")
# E8M0 holds only powers of two 2^-127 .. 2^127 (used for MX scales); it has no zero and no subnormals.
E8M0 = _reg(Format("e8m0", 1, -127, 2.0 ** 127, False, True, saturate=True))


def get(f):
    """Look up a Format by name, alias, torch dtype or Format."""
    if isinstance(f, Format):
        return f
    if f in _F:
        return _F[f]
    raise KeyError(f"unknown format {f!r}")


def _exp(x):
    """floor(log2|x|) computed exactly with frexp (x != 0, finite)."""
    _, e = torch.frexp(x)
    return (e - 1).to(F64)


def ulp(x, f):
    """ulp_f(x) = 2^(max(floor(log2|x|), emin) - p + 1): spacing of format f at |x| (sub_step for |x| < 2^emin)."""
    f = get(f)
    x = torch.as_tensor(x, dtype=F64)
    a = x.abs()
    fin = torch.isfinite(a) & (a > 0)
    e = torch.where(fin, _exp(torch.where(fin, a, torch.ones_like(a))), torch.full_like(a, f.emin)).clamp(min=f.emin)
    q = torch.exp2(e - f.p + 1)
    return torch.where(torch.isfinite(a), q, torch.full_like(a, math.inf))


def _overflow(y, x, f, saturate):
    sat = f.saturate if saturate is None else saturate
    big = y.abs() > f.max
    if sat:
        rep = torch.sign(x) * f.max
    elif f.has_inf:
        rep = torch.sign(x) * math.inf
    else:
        rep = torch.full_like(x, math.nan)
    return torch.where(big, rep, y)


def rn(x, f, saturate=None):
    """RN-even rounding of float64 x to format f (overflow -> inf; saturating formats e4m3fn/e2m1/e8m0 -> +-max, as torch casts do)."""
    f = get(f)
    x = torch.as_tensor(x, dtype=F64)
    q = ulp(x, f)
    y = torch.where(torch.isfinite(x), torch.round(x / q) * q, x)
    return _overflow(y, x, f, saturate)


def rz(x, f):
    """Round-toward-zero (truncation) of float64 x to format f; saturates at +-max."""
    f = get(f)
    x = torch.as_tensor(x, dtype=F64)
    q = ulp(x, f)
    y = torch.where(torch.isfinite(x), torch.trunc(x / q) * q, x)
    return torch.where(y.abs() > f.max, torch.sign(x) * f.max, y)


def neighbors(r, f):
    """For representable r: (next representable value below r, next representable above r)."""
    f = get(f)
    r = torch.as_tensor(r, dtype=F64)
    a = r.abs()
    up_a = a + ulp(a, f)
    gap_dn = torch.where(a > 0, ulp(a - ulp(a, f) / 4, f), torch.full_like(a, f.sub_step))
    dn_a = a - gap_dn                                       # may be negative when a == 0
    pos = r >= 0
    up = torch.where(pos, up_a, -dn_a)
    dn = torch.where(pos, dn_a, -up_a)
    return dn, up


def boundary_info(v, f):
    """r = RN_f(v), the two rounding boundaries adjacent to r (midpoints to its neighbours), and
    dist = distance from v to the nearer one (for representable v: half the smaller gap)."""
    f = get(f)
    v = torch.as_tensor(v, dtype=F64)
    r = rn(v, f, saturate=True)
    dn, up = neighbors(r, f)
    b_lo, b_hi = (r + dn) / 2, (r + up) / 2
    dist = torch.minimum((v - b_lo).abs(), (b_hi - v).abs())
    return r, b_lo, b_hi, dist


def tie_mask(v, f, rel=2.0 ** -20):
    """Elements of v within rel * ulp_f(v) of a rounding boundary or of a representable value (Addendum 1 D)."""
    r, _, _, dist = boundary_info(v, f)
    tol = rel * ulp(v, f)
    return (dist <= tol) | ((v - r).abs() <= tol)


# ----------------------------------------------------------------------------- E2M1 / E8M0 helpers
E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def e2m1_half_spacing(a):
    """Half-spacing of the E2M1 grid at |r| = a (0.25 below 2, 0.5 in [2, 4), 1 in [4, 6])."""
    a = torch.as_tensor(a, dtype=F64)
    return torch.where(a < 2, 0.25, torch.where(a < 4, 0.5, 1.0)).to(F64)


def e8m0_floor(x):
    """OCP MX scale exponent rule: 2^floor(log2 x) (x > 0)."""
    x = torch.as_tensor(x, dtype=F64)
    return torch.exp2(_exp(x.clamp_min(2.0 ** -127)))


def to_torch(x, f):
    """Round float32/float64 tensor x to f with real torch dtypes when available (for kernel emulations);
    falls back to the float64 emulation."""
    f = get(f)
    if f.torch_dtype is not None and f is not FP64:
        return x.to(f.torch_dtype).to(x.dtype)
    return rn(x.to(F64), f).to(x.dtype)
