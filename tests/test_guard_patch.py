"""Regression tests for the guard-only repair after the 2026-10-09 mathematical review.

Each case was a counterexample to the calculus as implemented at e447e916:
  * triton_fast elementary functions and division with a non-fp32 output were charged as if the fast fp32 result were
    the stored value, so fp16 subnormal or bf16 double rounding could fail a correct kernel. Those configurations are
    now rejected; the supported form rounds the fp32 result explicitly.
  * Overflow (A3) was detected at roundings and casts but not inside elementary functions or accumulations, so a correct
    kernel whose exact result is finite could fail instead of being reported inconclusive.
The last tests pin down two facts the repaired proofs rely on: value-copying operations move D and Wt unchanged
(while R may decrease, which the proof handles without new checkpoints), and the implemented rounding-interval check
keeps the sensitivity margin stated in Proposition 5.7.
"""
import importlib
import math

import pytest
import torch

from numoracle import formats as fm
from numoracle import refs
from numoracle import shadow as no

ck = importlib.import_module("numoracle.check")

F64 = torch.float64
FAST = "triton_fast"


def _verdict(o, S):
    return ck.check_max(o, S)["verdict"]


# ----------------------------------------------------------------------------- refused fast configurations
@pytest.mark.parametrize("name", sorted(no.FAST))
@pytest.mark.parametrize("out", ["fp16", "bf16", "e4m3"])
def test_fast_unary_rejects_non_fp32_output(name, out):
    x = no.shadow(torch.tensor([0.5, 2.0], dtype=F64))
    with pytest.raises(ValueError, match="triton_fast"):
        no.unary(name, x, out=out, lib=FAST)
    with no.math_profile(FAST), pytest.raises(ValueError, match="triton_fast"):
        no.unary(name, x, out=out)
    assert no.unary(name, x, out="fp32", lib=FAST).fmt is fm.FP32
    assert no.unary(name, x, out=None, lib=FAST).fmt is fm.FP32


@pytest.mark.parametrize("out", ["bf16", "fp16", None])
def test_fast_div_rejects_non_fp32_output(out):
    a, b = no.shadow(torch.tensor([1.0, 3.0], dtype=F64)), no.shadow(torch.tensor([3.0, 7.0], dtype=F64))
    with pytest.raises(ValueError, match="triton_fast"):
        no.div(a, b, out=out, lib=FAST)
    assert no.div(a, b, out="fp32", lib=FAST).fmt is fm.FP32
    no.div(a, b, out=out, lib="accurate")                      # the accurate profile is unchanged


@pytest.mark.parametrize("fixed", [False, True])
def test_fast_unary_with_explicit_rounding_covers_fp16_subnormals(fixed):
    """The former witness exp(-20) -> fp16: an fp32 library value rounded to fp16 lands in the subnormal range."""
    z = torch.tensor([-12.0, -15.0, -17.0, -20.0], dtype=F64)
    with no.options(fixed_inputs=fixed):
        for name, kernel in (("exp", torch.exp), ("sigmoid", torch.sigmoid)):
            S = no.round_to(no.unary(name, no.shadow(z), out="fp32", lib=FAST), "fp16")
            o = kernel(z.float()).half().double()
            assert _verdict(o, S) == "pass", name
        x = torch.tensor([1e-10, 1e-12], dtype=F64)
        S = no.round_to(no.sqrt(no.shadow(x), out="fp32", lib=FAST), "fp16")
        assert _verdict(torch.sqrt(x.float()).half().double(), S) == "pass"


def test_fast_div_with_explicit_rounding_passes_double_rounding():
    """Triton divides with div.full.f32 and then stores bf16; perturb the RN fp32 quotient by up to one fp32 ulp."""
    g = torch.Generator().manual_seed(0)
    n = 40000
    a = fm.rn(torch.randn(n, generator=g, dtype=F64), fm.FP32)
    b = fm.rn(torch.rand(n, generator=g, dtype=F64) + 0.5, fm.FP32)
    q32 = (a.float() / b.float())
    step = torch.randint(-1, 2, (n,), generator=g)
    q32 = torch.where(step > 0, torch.nextafter(q32, torch.full_like(q32, math.inf)),
                      torch.where(step < 0, torch.nextafter(q32, torch.full_like(q32, -math.inf)), q32))
    o = q32.to(torch.bfloat16).double()
    S = no.round_to(no.div(no.shadow(a), no.shadow(b), "fp32", lib=FAST), "bf16")
    rep = ck.check(o, S)
    assert rep["certified"]["verdict"] == "pass"


# ----------------------------------------------------------------------------- A3: overflow is inconclusive
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("prof", ["accurate", FAST])
def test_unary_overflow_is_inconclusive(fixed, prof):
    x = torch.tensor([100.0, 1.0], dtype=F64)
    with no.options(fixed_inputs=fixed):
        S = no.exp(no.shadow(x), out="fp32", lib=prof)
        rep = ck.check_max(torch.exp(x.float()).double(), S)
    assert rep["verdict"] == "inconclusive"
    assert rep["details"]["n_uncertified"] == 1 and rep["details"]["n_fail"] == 0
    assert math.isfinite(float(S.D[1]))


def test_unary_overflow_bf16_and_finite_neighbours():
    x = torch.tensor([89.0, 80.0, -3.0], dtype=F64)
    S = no.exp(no.shadow(x), out="bf16")
    o = torch.exp(x.float()).to(torch.bfloat16).double()
    rep = ck.check_max(o, S)
    assert rep["verdict"] == "inconclusive" and rep["details"]["n_uncertified"] == 1
    assert torch.isfinite(S.D[1:]).all()
    bad = o.clone()
    bad[2] *= 1.25                                                # a real fault elsewhere still fails
    assert ck.check_max(bad, S)["verdict"] == "fail"


@pytest.mark.parametrize("acc_mode", ["rn", ("rz", 16)])
@pytest.mark.parametrize("fixed", [False, True])
def test_accumulation_overflow_is_inconclusive(acc_mode, fixed):
    v = fm.rn(torch.tensor([3e38, 3e38, -3e38], dtype=F64), fm.FP32)
    with no.options(acc_mode=acc_mode, fixed_inputs=fixed):
        S = no.sum(no.shadow(v), 0, acc="fp32", out="fp32")
        o32 = (v[0].float() + v[1].float()) + v[2].float()          # a correct sequential kernel overflows
        assert _verdict(o32.double(), S) == "inconclusive"
        A = fm.rn(torch.tensor([[3e38, 3e38, -3e38]], dtype=F64), fm.FP32)
        M = no.matmul(no.shadow(A), no.shadow(torch.ones(3, 1, dtype=F64)), acc="fp32", out="fp32")
        assert _verdict(torch.tensor([[math.inf]], dtype=F64), M) == "inconclusive"
        C = no.cumsum(no.shadow(v), 0, acc="fp32", out=None)
        assert math.isfinite(float(C.D[0])) and math.isinf(float(C.D[1]))


@pytest.mark.parametrize("fixed", [False, True])
def test_fast_div_overflow_is_inconclusive(fixed):
    with no.options(fixed_inputs=fixed):
        a = no.shadow(torch.tensor([3e38, 1.0], dtype=F64))
        b = no.shadow(torch.tensor([0.5, 4.0], dtype=F64))
        S = no.div(a, b, "fp32", lib=FAST)
    assert S.fixed_inputs is fixed
    rep = ck.check_max(torch.tensor([math.inf, 0.25], dtype=F64), S)
    assert rep["verdict"] == "inconclusive" and rep["details"]["n_uncertified"] == 1


@pytest.mark.parametrize("acc_mode", ["rn", ("rz", 16)])
@pytest.mark.parametrize("fixed", [False, True])
def test_mean_partial_sum_overflow_is_inconclusive(acc_mode, fixed):
    """A sum-then-divide mean accumulates the unscaled terms; their partial sums can overflow although the mean is
    finite. The guard must use the physical partial sums, not the terms already divided by n."""
    with no.options(acc_mode=acc_mode, fixed_inputs=fixed):
        x2 = torch.tensor([3e38, 3e38], dtype=torch.float32)
        S2 = no.mean(no.shadow(x2.double()), 0, acc="fp32", out="fp32")
        o2 = (x2[0] + x2[1]) / 2                                      # inf in fp32
        x3 = torch.tensor([3e38, 3e38, -3e38], dtype=torch.float32)  # exact mean 1e38, cancellation after overflow
        S3 = no.mean(no.shadow(x3.double()), 0, acc="fp32", out="fp32")
        o3 = ((x3[0] + x3[1]) + x3[2]) / 3
        for o, S in ((o2, S2), (o3, S3)):
            assert math.isfinite(float(S.v))
            rep = ck.check_max(o.double(), S)
            assert rep["verdict"] == "inconclusive" and rep["details"]["n_uncertified"] == 1, rep["details"]
            assert rep["details"]["n_fail"] == 0
        ctrl = no.mean(no.shadow(torch.tensor([1e38, 1e38], dtype=F64)), 0, acc="fp32", out="fp32")
        assert torch.isfinite(ctrl.D).all()                        # partial sum 2e38 stays finite: no guard


@pytest.mark.parametrize("fixed", [False, True])
def test_rmsnorm_mean_overflow_is_inconclusive(fixed):
    """Downstream effect: sum(x^2)/4 overflows to inf, rsqrt gives 0 and the kernel outputs zeros for a reference of
    ones. With the mean guard the outputs are uncertified, never failed."""
    with no.options(fixed_inputs=fixed):
        x = torch.full((1, 4), 1e19, dtype=torch.float32)
        w = torch.ones(4, dtype=torch.float32)
        S = refs.rmsnorm(no.shadow(x.double()), no.shadow(w.double()), eps=1e-6, out="fp32")
        o = x * torch.rsqrt(x.square().sum(-1, keepdim=True) / 4 + 1e-6) * w
        rep = ck.check_max(o.double(), S)
    assert torch.allclose(S.v, torch.ones_like(S.v))
    assert rep["verdict"] == "inconclusive" and rep["details"]["n_uncertified"] == 4 and rep["details"]["n_fail"] == 0


def test_guards_do_not_touch_ordinary_values():
    g = torch.Generator().manual_seed(1)
    x = no.round_to(no.shadow(torch.randn(8, 64, generator=g, dtype=F64)), "bf16")
    outs = [no.exp(x, "fp32"), no.exp(x, "fp32", lib=FAST), no.sum(x, -1, acc="fp32", out="fp32"),
            no.matmul(x, no.transpose(x, 0, 1)), no.cumsum(x, -1), no.div(x, no.add(x.v.abs(), 1.0), "fp32", lib=FAST)]
    with no.options(acc_mode=("rz", 8)):
        outs.append(no.matmul(x, no.transpose(x, 0, 1)))
    for S in outs:
        assert torch.isfinite(S.D).all()


# ----------------------------------------------------------------------------- facts used by the repaired proofs
def _three_components(shape):
    one = torch.ones(shape, dtype=F64)
    C = lambda orig: no.Comp(one.clone(), one.clone(), one.clone(), one.clone(), orig=orig)
    a, b = no.new_id(), no.new_id()
    return no.Shadow(torch.zeros(shape, dtype=F64), D=0.25 * one,
                     comps={frozenset({0}): C({a}), frozenset({1}): C({b}), frozenset(): C({a, b})})


def test_transport_moves_D_and_Wt_but_may_lower_R():
    """Merging disjoint components inside one overlap group lowers R (sqrt 2 + 1 < 3). The proof therefore defines each
    checkpoint's tail event with the smallest R among the summaries of the checkpoint and its copies; it needs D and Wt
    to be transported exactly, which is what this test checks."""
    x = _three_components((2, 3))
    y = no.reshape(x, (6,))
    assert torch.allclose(y.R(), torch.full((6,), math.sqrt(2) + 1, dtype=F64))
    assert torch.all(x.R() == 3)
    assert torch.equal(y.D, x.D.reshape(6)) and torch.equal(y.Wt(), x.Wt().reshape(6))
    assert y.m_int == x.m_int


@pytest.mark.parametrize("op", ["reshape", "getitem", "expand", "gather_dup", "index_select_dup", "roll", "flip",
                                "repeat", "permute", "where", "cat"])
def test_value_copying_ops_transport_D_and_Wt(op):
    x = _three_components((2, 3))
    D, W = x.D, x.Wt()
    if op == "reshape":
        y, d, w = no.reshape(x, (6,)), D.reshape(6), W.reshape(6)
    elif op == "getitem":
        y, d, w = x[1], D[1], W[1]
    elif op == "expand":
        x1 = x[:, :1]
        y, d, w = no.expand(x1, (2, 3)), D[:, :1].expand(2, 3), W[:, :1].expand(2, 3)
    elif op == "gather_dup":
        idx = torch.tensor([[0, 0, 2], [1, 1, 1]])
        y, d, w = no.gather(x, 1, idx), torch.gather(D, 1, idx), torch.gather(W, 1, idx)
    elif op == "index_select_dup":
        idx = torch.tensor([2, 2, 0])
        y, d, w = no.index_select(x, 1, idx), D.index_select(1, idx), W.index_select(1, idx)
    elif op == "roll":
        y, d, w = no.roll(x, 1, 1), D.roll(1, 1), W.roll(1, 1)
    elif op == "flip":
        y, d, w = no.flip(x, 0), D.flip(0), W.flip(0)
    elif op == "repeat":
        y, d, w = no.repeat(x, 2, 0), D.repeat(2, 1), W.repeat(2, 1)
    elif op == "permute":
        y, d, w = no.permute(x, (1, 0)), D.permute(1, 0), W.permute(1, 0)
    elif op == "where":
        m = torch.tensor([[True, False, True], [False, True, False]])
        z = no.const(0.0, like=x)
        y, d, w = no.where(m, x, z), torch.where(m, D, 0.0), torch.where(m, W, 0.0)
    else:
        y, d, w = no.cat([x, x[:, :1]], 1), torch.cat([D, D[:, :1]], 1), torch.cat([W, W[:, :1]], 1)
    assert torch.equal(y.D, d)
    assert torch.allclose(y.Wt(), w, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", ["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("scale", [1.0, 1024.0, 2.0 ** -10])
def test_rounding_interval_rejects_truncation_beyond_margin(fmt, scale):
    """Proposition 5.7 with the implemented bound: B- = ulp/8, positions phi in (5/8 + 1e-4, 7/8) of the spacing,
    a round-toward-zero store is rejected (precision p <= 24, so A4's shift is below 1e-4 ulp)."""
    f = fm.get(fmt)
    ulp = float(fm.ulp(torch.tensor([1.5 * scale], dtype=F64), f))
    base = fm.rn(torch.tensor([1.5 * scale], dtype=F64), f)
    phis = torch.tensor([5 / 8 + 1.0001e-4, 0.65, 0.75, 0.86, 7 / 8 - 1e-6], dtype=F64)
    v = base + phis * ulp
    pre = no.Shadow(v, D=torch.full_like(v, ulp / 8))
    S = no.round_to(pre, fmt)
    trunc = base.expand_as(v)                                     # RZ of v is the lower neighbour
    rep = ck.check_rounded(trunc, S)
    assert rep["details"]["n_disallowed"] == len(phis), rep["details"]
    assert ck.check_rounded(fm.rn(v, f), S)["verdict"] == "pass"   # the correct RN store passes
