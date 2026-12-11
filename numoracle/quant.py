"""Quantizers in accuracy mode (rule 10): the reference is the UNQUANTIZED math, quantization adds error.

Kernel model: the scale is computed from the kernel's own (perturbed) input, s~ = RN_sf(amax~ / max_f); codes
q = RN_f(clamp(fl32(x~ / s~))); dequantized x^ = q s~ (stored in `out`, default fp32).
Rule: scales are computed from |v|, inflated by rho = E_hp / amax to cover perturbed inputs (Addendum 4 section 1),
which gives an interval [s_lo, s_hi] for s~ (RN is monotone). Per element, with B_e = E_hp and r_max = (|v| + B_e)/s_lo:
  E = (grid half-spacing at min(r_max, max_f) + u_fp32 r_max + eta_fp32) * s_hi.
      The half-spacing includes subnormal bins; revised A5.1 keeps underflow in this random component.
  clipping error max(0, |v| + B_e - max_f s_lo) goes to D;  D += D_in;  the quantization error is a new private
  component with a fresh id (merged with the input's private component per Addendum 4 section 3): P = E^2,
  Vu = E^2/3, or |v|^2 on flush as in Addendum 4; Vw = E^2; W = E.
The scale itself carries no additive error in accuracy mode (x^ = q s~ uses the same s~ it was quantized with); its
uncertainty only widens [s_lo, s_hi].
"""
import math

import torch

from . import formats as fm
from .shadow import F64, FP32, Comp, Shadow, _as_shadow, _put, getitem, new_id, pad_last, round_to

U32 = fm.FP32.u


def _groups(t, gran, block=None):
    """Reshape t (..., K) into (..., G, m) groups over which one scale is shared. Returns (view, unview)."""
    shape = t.shape
    if gran == "tensor":
        return t.reshape(1, -1), lambda g: g.reshape(shape)
    if gran == "row":
        return t.reshape(-1, shape[-1]), lambda g: g.reshape(shape)
    g = block if gran == "block" else int(gran.split(":")[1])
    K = shape[-1]
    assert K % g == 0, f"K={K} must be a multiple of the group size {g} (pad first)"
    return t.reshape(-1, g), lambda x: x.reshape(shape)


def _gmax(t, gran, block=None):
    gv, ungv = _groups(t, gran, block)
    return ungv(gv.amax(-1, keepdim=True).expand(gv.shape))


def _finish(x, v, E, D_clip, flush, out):
    """D += D_in + clipping; new private quantization component (fresh id): P = E^2, W = E, Vw = E^2,
    Vu = E^2/3 (|v|^2 on flush); then round to out. Underflow stays in E (revised A5.1)."""
    comps = dict(x.comps)
    vu = torch.where(flush, v.abs() ** 2, E * E / 3)
    _put(comps, frozenset(), Comp(E * E, vu, E * E, E, orig={new_id()}))
    return round_to(Shadow(v, x.D + D_clip, comps, None, None, x.deff, x.m_int + v.numel(), parents=(x,), fold=True), out)


def _padded(fn):
    """Blocked quantizers: pad K with exact zeros to a multiple of the block (as the kernels do), slice back."""
    def wrapper(x, block, *a, return_info=False, **k):
        x = _as_shadow(x)
        K = x.shape[-1]
        pad = -K % block
        if pad:
            x = pad_last(x, pad)
        res = fn(x, block, *a, return_info=return_info, **k)
        if not pad:
            return res
        cut = lambda S: getitem(S, (Ellipsis, slice(0, K)))
        if return_info:
            S, info = res
            return cut(S), {n: (t[..., :K] if torch.is_tensor(t) and t.shape == x.shape else t) for n, t in info.items()}
        return cut(res)
    wrapper.__doc__ = fn.__doc__
    wrapper.__name__ = fn.__name__
    return wrapper


def _half_spacing(r, f):
    if f.name == "e2m1":
        return fm.e2m1_half_spacing(r)
    return fm.ulp(r, f) / 2


def _element_error(a, Be, s_lo, s_hi, f):
    """Per-element quantization error (Appendix A, quantizers). With x~ in [v - B_e, v + B_e] and s~ in [s_lo, s_hi]:
    the fp32 division r~ = fl32(x~/s~) has a centered event of size at most q_d = u32 r_max + eta32, so
    |r~| <= r_div = r_max (1 + u32) + eta32 (it may cross a binade, hence the grid spacing is taken at r_div); the grid
    rounding of an unclipped r~ has a centered event of at most half the grid spacing at r_div. Both scale by s~ <= s_hi.
    Where clipping is possible (r_div > max_f), the clipping indicator depends on the division event, so that event is
    not centered there: the clipping residual (at most |x~| - max_f s_lo, or s_hi q_d when the division pushed r~ over
    max_f) and the division event on clipped elements (s_hi q_d) are charged to D."""
    rmax = (a + Be) / s_lo
    qd = U32 * rmax + fm.FP32.eta
    r_div = rmax * (1 + U32) + fm.FP32.eta
    E = (_half_spacing(r_div.clamp(max=f.max), f) + qd) * s_hi
    clip = r_div > f.max
    D_clip = torch.where(clip, (a + Be - f.max * s_lo).clamp_min(0) + 2 * s_hi * qd, torch.zeros_like(rmax))
    flush = rmax < f.sub_step / 2
    return E, D_clip, flush


def quant_fp8(x, fmt="e4m3", granularity="tensor", scale_fmt="fp32", out=FP32, return_info=False):
    """Dynamic FP8 quantization, granularity in {tensor, row, group:g}: s~ = RN_sf(fl32(amax~/max_f)), x^ = q s~.
    Accuracy-mode error rule of this module's docstring."""
    x = _as_shadow(x)
    f, sf = fm.get(fmt), fm.get(scale_fmt)
    v, a = x.v, x.v.abs()
    Be = x.E_hp()
    amax = _gmax(a, granularity)
    Dlt = _gmax(Be, granularity)
    tiny = 2.0 ** -126
    s_of = lambda am: fm.rn(fm.rn(am / f.max, fm.FP32), sf).clamp_min(tiny)
    s_ref, s_lo, s_hi = s_of(amax), s_of((amax - Dlt).clamp_min(0)), s_of(amax + Dlt)
    E, D_clip, flush = _element_error(a, Be, s_lo, s_hi, f)
    S = _finish(x, v, E, D_clip, flush, out)
    if return_info:
        codes = fm.rn(fm.rn(v / s_ref, fm.FP32).clamp(-f.max, f.max), f)
        return S, dict(scale=s_ref, codes=codes, s_lo=s_lo, s_hi=s_hi)
    return S


def quant_nvfp4(x, block=16, out=FP32, return_info=False):
    return _quant_nvfp4(x, block, out, return_info=return_info)


@_padded
def _quant_nvfp4(x, block=16, out=FP32, return_info=False):
    """NVFP4: global fp32 scale g = amax/(448*6), E4M3 block scale sb = RN_e4m3(amax_b/(6 g)) (0 -> 1), S = fl32(sb g),
    E2M1 codes. Error rule of this module's docstring with [S_lo, S_hi] from the perturbed global and block amax."""
    x = _as_shadow(x)
    v, a = x.v, x.v.abs()
    Be = x.E_hp()
    f = fm.E2M1
    ag, dg = a.amax(), Be.amax()
    g_of = lambda am: fm.rn(am / (448.0 * 6.0), fm.FP32).clamp_min(1e-30)
    g_ref, g_lo, g_hi = g_of(ag), g_of((ag - dg).clamp_min(0)), g_of(ag + dg)
    ab, db = _gmax(a, "block", block), _gmax(Be, "block", block)

    def S_of(am, g_div, g_mul):
        sb = fm.rn(fm.rn(am / (6.0 * g_div), fm.FP32), fm.E4M3)
        sb = torch.where(sb == 0, torch.ones_like(sb), sb)
        return fm.rn(sb * g_mul, fm.FP32)
    S_ref = S_of(ab, g_ref, g_ref)
    sb_lo = fm.rn(fm.rn((ab - db).clamp_min(0) / (6.0 * g_hi), fm.FP32), fm.E4M3)
    S_lo = fm.rn(torch.where(sb_lo == 0, torch.full_like(sb_lo, 2.0 ** -9), sb_lo) * g_lo, fm.FP32)
    S_hi = torch.maximum(S_of(ab + db, g_lo, g_hi), fm.rn(g_hi, fm.FP32))        # sb = 1 replacement for zero blocks
    E, D_clip, flush = _element_error(a, Be, S_lo, S_hi, f)
    Sh = _finish(x, v, E, D_clip, flush, out)
    if return_info:
        codes = fm.rn(fm.rn(v / S_ref, fm.FP32), f)
        return Sh, dict(scale=S_ref, codes=codes, S_lo=S_lo, S_hi=S_hi)
    return Sh


def quant_mxfp4(x, block=32, out=FP32, return_info=False):
    return _quant_mxfp4(x, block, out, return_info=return_info)


@_padded
def _quant_mxfp4(x, block=32, out=FP32, return_info=False):
    """MXFP4: E8M0 block scale S = 2^(floor(log2 amax_b) - 2) (OCP floor rule, emax(E2M1) = 2), E2M1 codes.
    Error rule of this module's docstring with [S_lo, S_hi] from the perturbed block amax."""
    x = _as_shadow(x)
    v, a = x.v, x.v.abs()
    Be = x.E_hp()
    ab, db = _gmax(a, "block", block), _gmax(Be, "block", block)
    S_of = lambda am: fm.e8m0_floor(am.clamp_min(1e-30)) / 4
    S_ref, S_lo, S_hi = S_of(ab), S_of((ab - db).clamp_min(1e-30)), S_of(ab + db)
    E, D_clip, flush = _element_error(a, Be, S_lo, S_hi, fm.E2M1)
    Sh = _finish(x, v, E, D_clip, flush, out)
    if return_info:
        return Sh, dict(scale=S_ref, codes=fm.rn(v / S_ref, fm.E2M1))
    return Sh


quant_nvfp4.__doc__ = _quant_nvfp4.__doc__
quant_mxfp4.__doc__ = _quant_mxfp4.__doc__
