"""Regression tests required by Addenda 1-3 (CPU). Run with `pytest -s` to see the reported numbers."""
import math
import statistics

import pytest
import torch
import torch.nn.functional as F

import numoracle.shadow as no
from numoracle import formats as fm
from numoracle import refs as R
from numoracle.check import check, check_flips, check_max, check_moment, check_rounded, format_report

BF16, F64 = torch.bfloat16, torch.float64


def _say(*a):
    print("\n   ", *a, end="")


# ============================================================================ Addendum 1, E
def _signs(n, seed=0):
    return torch.where(torch.rand(n, generator=torch.Generator().manual_seed(seed)) < 0.5, -1.0, 1.0)


def test_add1_e1_tie_counterexample():
    """x = +-(1+2^-8) (exact rounding midpoints), N=4096, bf16 RN-even cast: check_rounded passes (all exact);
    check_moment(auto) selects 'worst' and passes; forced 'uniform' is reported as an assumption violation."""
    x = (_signs(4096) * (1 + 2.0 ** -8)).float()
    S = no.cast(no.shadow(x), "bf16")
    o = x.to(BF16).double()
    cr = check_rounded(o, S)
    assert cr["verdict"] == "pass" and cr["details"]["n_exact"] == 4096
    ma = check_moment(o, S)
    assert ma["details"]["model"] == "worst" and ma["verdict"] == "pass"
    mu = check_moment(o, S, model="uniform")
    assert mu["verdict"] == "assumption_violation"
    _say(f"check_rounded exact {cr['details']['n_exact']}/4096; auto -> {ma['details']['model']} "
         f"(tie fraction {ma['details']['tie_fraction']:.3f}), Z={ma['details']['Z']:.3f} <= tau={ma['details']['tau']:.3f}; "
         f"forced uniform: Z={mu['details']['Z']:.3f} -> {mu['verdict']}")


@pytest.mark.parametrize("which", ["1+3*2^-9", "continuous"])
def test_add1_e2_not_tie(which):
    """x = +-(1+3*2^-9) (not a tie) and random continuous x: all checks pass, auto selects 'uniform'."""
    if which == "continuous":
        x = torch.randn(4096, generator=torch.Generator().manual_seed(1)).float()
    else:
        x = (_signs(4096) * (1 + 3 * 2.0 ** -9)).float()
    S = no.cast(no.shadow(x), "bf16")
    rep = check(x.to(BF16).double(), S)
    assert rep["certified"]["verdict"] == "pass" and rep["statistical"]["verdict"] == "pass"
    m = rep["statistical"]["details"]["checks"][0]["details"]
    assert m["model"] == "uniform"
    _say(f"{which}: certified pass, statistical pass, model={m['model']}, tie fraction={m['tie_fraction']:.4f}, Z={m['Z']:.3f}")


def test_add1_e3_truncating_cast():
    """Truncating cast (RZ) on random continuous x: check_rounded fails, disallowed elements >> budget."""
    x = torch.randn(4096, generator=torch.Generator().manual_seed(2)).float()
    S = no.cast(no.shadow(x), "bf16")
    o = fm.rz(x.double(), "bf16")
    cr, fl = check_rounded(o, S), check_flips(o, S)
    assert cr["verdict"] == "fail" and fl["verdict"] == "fail"
    assert cr["details"]["n_disallowed"] > 10 * fl["details"]["budget"]
    _say(f"RZ: check_rounded disallowed {cr['details']['n_disallowed']}/4096, flip budget {fl['details']['budget']:.1f}")


# ============================================================================ Addendum 2, section 3
def test_add2_blocker1_witness():
    """v = 1, D = 1/16, P = 0, o = 1.0625 (several bf16 ulps away): the certified layer passes."""
    pre = no.Shadow(torch.tensor([1.0], dtype=F64), torch.tensor([1 / 16], dtype=F64))
    S = no.round_to(pre, "bf16")
    rep = check(torch.tensor([1.0625], dtype=F64), S)
    assert rep["certified"]["verdict"] == "pass"
    _say(format_report(rep, "      ").replace("\n", "\n    "))


def _broadcast_witness(j):
    """Scalar s = sum of 64 bf16-rounded terms a_k = 1.5 + eps_k 2^-9 (j of the eps_k are +1); every rounding error is
    -eps_k 2^-9, so the error of s is -(2j - 64) 2^-9. s is broadcast to y_i = s * x_i, i < 4096 (fp32)."""
    eps = torch.tensor([1.0] * j + [-1.0] * (64 - j))
    a = (1.5 + eps * 2.0 ** -9).float()
    x = (0.5 + torch.rand(4096, generator=torch.Generator().manual_seed(7))).float()
    sS = no.sum(no.cast(no.shadow(a), "bf16"), 0, acc="fp32", out="fp32")
    S = no.mul(no.shadow(x), no.reshape(sS, (1,)), out="fp32")
    o = (a.to(BF16).float().sum() * x).double()
    return S, o


def test_add2_blocker2_broadcast_enumeration():
    """One scalar error broadcast to 4096 outputs: exact enumeration over the Binomial(64, 1/2) outcomes. Certified layer
    passes on every outcome; statistical layer reports 'inconclusive' (G = 1)."""
    p_cert_fail, verdicts, Gs = 0.0, set(), set()
    worst = 0.0
    for j in range(65):
        S, o = _broadcast_witness(j)
        rep = check(o, S)
        w = math.comb(64, j) / 2.0 ** 64
        if rep["certified"]["verdict"] != "pass":
            p_cert_fail += w
        verdicts.add(rep["statistical"]["verdict"])
        Gs.add(rep["statistical"]["details"]["checks"][0]["details"]["G"])
        worst = max(worst, rep["ratio"])
    assert p_cert_fail == 0.0 and verdicts == {"inconclusive"} and Gs == {1}
    _say(f"65 outcomes: P(certified fail) = {p_cert_fail}, max |o-v|/B = {worst:.3f}, statistical verdicts {verdicts}, G = {Gs}")


def _rms_emul(x, w, chunk=None):
    xf = x.float()
    if chunk is None:
        ms = xf.pow(2).mean(-1, keepdim=True)
    else:
        ms = (xf * xf).view(xf.shape[0], -1, chunk).sum(-1).sum(-1, keepdim=True) / xf.shape[1]
    return (xf * torch.rsqrt(ms + 1e-6) * w.float()).to(BF16)


@pytest.mark.slow
def test_add2_row_shared_normalizer():
    """RMSNorm-style per-row rsqrt, 512 rows x 4096 cols: G = 512, the statistical layer runs; false-alarm rate on correct
    emulations over 200 trials <= 1/200 (certified layer: 0)."""
    stat_fail, cert_fail, Gs, Zs, n = 0, 0, set(), [], 0
    for t in range(200):
        g = torch.Generator().manual_seed(1000 + t)
        x = torch.randn(512, 4096, generator=g).to(BF16)
        w = (1 + 0.1 * torch.randn(4096, generator=g)).to(BF16)
        S = R.rmsnorm(no.shadow(x), no.shadow(w))
        o = _rms_emul(x, w, chunk=None if t % 2 == 0 else 128).double()
        rep = check(o, S)
        m = rep["statistical"]["details"]["checks"][0]["details"]
        Gs.add(m["G"]); Zs.append(m["Z"]); n += 1
        stat_fail += rep["statistical"]["verdict"] == "fail"
        cert_fail += rep["certified"]["verdict"] == "fail"
    assert Gs == {512} and stat_fail <= 1 and cert_fail == 0
    _say(f"G = {Gs}; statistical false alarms {stat_fail}/{n}, certified {cert_fail}/{n}; median Z {statistics.median(Zs):.3f}")


# ============================================================================ Addendum 3, section 4
def test_add3_W1():
    """W1: x = ones(4096), a = 1+3*2^-9 cast to bf16, y = sum(x*a): certified layer passes, bound >= 8."""
    a = torch.tensor([1 + 3 * 2.0 ** -9]).float()
    x = torch.ones(4096)
    S = no.sum(no.mul(no.shadow(x), no.cast(no.shadow(a), "bf16"), out="fp32"), 0, acc="fp32", out="fp32")
    o = (x * a.to(BF16).float()).sum().double()
    rep = check(o, S)
    B = float(S.bound())
    assert rep["certified"]["verdict"] == "pass" and B >= 8
    _say(f"|o - v| = {abs(float(o) - float(S.v)):.3f}, certified bound B = {B:.4f} (>= 8), certified {rep['certified']['verdict']}")


@pytest.mark.slow
def test_add3_W2():
    """W2: 512 x 4096, per-row w_r ~ U(0.5, 2) cast to bf16, y = x*w then sum over cols: 0/200 certified false alarms;
    matmul y@W, W ~ U(0, .04) (all positive): 0/50. Reports median max(|o-v|/B)."""
    fails = dict(sum=0, mm=0)
    ratios = dict(sum=[], mm=[])
    for t in range(200):
        g = torch.Generator().manual_seed(t)
        X = (0.5 + torch.rand(512, 4096, generator=g)).float()
        w = (0.5 + 1.5 * torch.rand(512, 1, generator=g)).float()
        W = (0.04 * torch.rand(4096, 64, generator=g)).float()
        yS = no.mul(no.shadow(X), no.cast(no.shadow(w), "bf16"), out="fp32")
        yk = X * w.to(BF16).float()
        cases = [("sum", no.sum(yS, 1, acc="fp32", out="fp32"), yk.sum(1))]
        if t < 50:
            cases.append(("mm", no.matmul(yS, no.shadow(W), acc="fp32", out="fp32"), yk @ W))
        for k, S, o in cases:
            r = check_max(o.double(), S)
            fails[k] += r["verdict"] != "pass"
            ratios[k].append(r["details"]["max_ratio"])
    assert fails == dict(sum=0, mm=0)
    _say(f"sum: certified false alarms {fails['sum']}/200, median max|o-v|/B {statistics.median(ratios['sum']):.3f}; "
         f"matmul (W>0): {fails['mm']}/50, median {statistics.median(ratios['mm']):.3f}")


# ============================================================================ further regressions found while implementing
def test_gather_repeated_indices_are_shared():
    """gather with repeated indices reuses one element's error: dim joins the keys (broadcasting rule of Addendum 3),
    so a later reduction adds those copies coherently (certified passes on a 64-fold duplicated bf16 rounding)."""
    x = (1.5 + 2.0 ** -9 * torch.ones(8)).float()                    # every rounding error is -2^-9
    S = no.cast(no.shadow(x), "bf16")
    idx = torch.arange(8).repeat_interleave(64)
    G = no.gather(S, 0, idx)
    assert all(0 in k for k in G.comps)
    T = no.sum(G, 0, acc="fp32", out="fp32")
    o = x.to(BF16).float()[idx].sum().double()
    assert check(o, T)["certified"]["verdict"] == "pass"


# ============================================================================ Addendum 4, section 9
import numpy as np                                                    # noqa: E402

from numoracle.quant import quant_fp8, quant_nvfp4                   # noqa: E402
from tests.emulations import KINDS, gen, nvfp4, q8                   # noqa: E402


def _fp8_emul(X):
    s = (X.abs().amax() / 448.0).float()
    return q8(X / s) * s


@pytest.mark.slow
@pytest.mark.parametrize("fmt", ["fp8", "nvfp4"])
def test_add4_fallback_gram(fmt):
    """9.2: G = Xh Xh^T with Xh = fp8(X) / nvfp4(X), fp32 accumulation: shared ids -> rule (ii). 0/200 certified false
    alarms; median ratio on the diagonal. Negative control: rule (i) forced on the same case."""
    fails, fails_forced, diag = 0, 0, []
    for t in range(200):
        X = gen(KINDS[t % 4], (32, 1024), 500 + t)
        Xh = _fp8_emul(X) if fmt == "fp8" else nvfp4(X)
        o = (Xh @ Xh.T).double()
        q = (lambda S: quant_fp8(S, "e4m3", "tensor", out="fp32")) if fmt == "fp8" else (lambda S: quant_nvfp4(S, out="fp32"))
        Xq = q(no.shadow(X))
        S = no.matmul(Xq, no.transpose(Xq, -1, -2), acc="fp32", out="fp32")
        r = check_max(o, S)
        fails += r["verdict"] != "pass"
        B = S.bound()
        diag.append(float(((o - S.v).abs() / B).diagonal().max()))
        with no.options(force_ordered=True):
            Xq2 = q(no.shadow(X))
            S2 = no.matmul(Xq2, no.transpose(Xq2, -1, -2), acc="fp32", out="fp32")
        fails_forced += check_max(o, S2)["verdict"] != "pass"
    assert fails == 0
    _say(f"{fmt}: certified false alarms {fails}/200, median max diag |o-v|/B {statistics.median(diag):.3f}; "
         f"negative control (rule (i) forced): {fails_forced}/200 trials fail")


def test_add4_quadrature():
    """9.3: y = bf16(x1) + bf16(x2) in fp32, independent x1, x2, no output rounding: median Z (uniform) in [0.6, 1.0],
    0/200 false alarms."""
    Zs, fa = [], 0
    for t in range(200):
        g = torch.Generator().manual_seed(t)
        x1, x2 = torch.randn(4096, generator=g), torch.randn(4096, generator=g)
        S = no.add(no.cast(no.shadow(x1), "bf16"), no.cast(no.shadow(x2), "bf16"), out=None)
        o = (x1.to(BF16).float() + x2.to(BF16).float()).double()
        rep = check(o, S)
        fa += rep["certified"]["verdict"] != "pass" or rep["statistical"]["verdict"] == "fail"
        Zs.append(check_moment(o, S, model="uniform")["details"]["Z"])
    med = statistics.median(Zs)
    assert fa == 0 and 0.6 <= med <= 1.0
    _say(f"median Z (uniform) {med:.3f}, false alarms {fa}/200")


def test_add4_mult_structural():
    """9.4: P of sum(cat(xh, xh)) equals 4 x P of sum(xh) (no accumulation term)."""
    x = torch.randn(1000, generator=torch.Generator().manual_seed(3))
    xh = no.cast(no.shadow(x), "bf16")
    s1 = no.sum(xh, 0, acc=None, out=None)
    s2 = no.sum(no.cat([xh, xh], 0), 0, acc=None, out=None)
    P1 = sum(c.P for c in s1.comps.values())
    P2 = sum(c.P for c in s2.comps.values())
    assert torch.allclose(P2, 4 * P1)
    _say(f"P(sum(cat(xh, xh))) / P(sum(xh)) = {float(P2 / P1):.6f}")


def _gelu_cases():
    a_lin = torch.linspace(-9, 9, 65536).to(BF16).float()
    yield "linspace(-9, 9, 65536)", a_lin
    for k in KINDS:
        yield k, (gen(k, (64, 1024), 77) * 3).to(BF16).float()


def test_add4_gelu():
    """9.5: F.gelu (tanh and erf), fp32 and bf16 outputs, on linspace(-9, 9, 65536) and all data kinds: 0 failures.
    Reports max |err| / (u |a|) of the fp32 outputs."""
    worst = {}
    for approx, name in (("tanh", "gelu_tanh"), ("none", "gelu_erf")):
        for label, a in _gelu_cases():
            S32 = no.unary(name, no.shadow(a), out="fp32")
            o32 = F.gelu(a, approximate=approx)
            assert check_max(o32.double(), S32)["verdict"] == "pass", (name, label, "fp32")
            Sb = no.cast(S32, "bf16")
            assert check(o32.to(BF16).double(), Sb)["certified"]["verdict"] == "pass", (name, label, "bf16")
            r = ((o32.double() - S32.v).abs() / (fm.FP32.u * a.double().abs()).clamp_min(1e-300))
            r = r[a != 0]
            worst[name] = max(worst.get(name, 0.0), float(r.max()))
    _say("max |err| / (u |a|): " + ", ".join(f"{k} {v:.3f}" for k, v in worst.items()) + " (LIB uses 8)")


@pytest.mark.slow
def test_add4_convexity():
    """9.6: sum over n = 65536 of exp(xh), xh = bf16(x), x ~ N(0, 2^2), fp32 exp and sum: 0/200."""
    fa, rat = 0, []
    for t in range(200):
        x = 2 * torch.randn(65536, generator=torch.Generator().manual_seed(t))
        S = no.sum(no.exp(no.cast(no.shadow(x), "bf16"), out="fp32"), 0, acc="fp32", out="fp32")
        o = torch.exp(x.to(BF16).float()).sum().double()
        r = check_max(o, S)
        fa += r["verdict"] != "pass"
        rat.append(r["details"]["max_ratio"])
    assert fa == 0
    _say(f"false alarms {fa}/200, median |o-v|/B {statistics.median(rat):.3f}")


LOG2E = 1.4426950408889634


def _exp_fast(x):
    """CPU emulation of the Triton fast exp: exp2(fp32(x log2 e)), plus 2 ulp."""
    e = torch.exp2((x * LOG2E).float())
    for _ in range(2):
        e = torch.nextafter(e, torch.full_like(e, math.inf))
    return e


def test_add4_profile():
    """9.7: softmax with the emulated fast exp, fp32 output, 200 trials: false alarms under "accurate" (expected > 0)
    and under "triton_fast" (must be 0)."""
    fa = dict(accurate=0, triton_fast=0)
    for t in range(200):
        x = (gen(KINDS[t % 4], (16, 256), 900 + t) * 3).to(BF16)
        xf = x.float()
        e = _exp_fast(xf - xf.amax(-1, keepdim=True))
        o = (e / e.sum(-1, keepdim=True)).double()
        for prof in fa:
            with no.math_profile(prof):
                S = no.softmax(no.shadow(x), -1, acc="fp32", out="fp32")
            fa[prof] += check_max(o, S)["verdict"] != "pass"
    assert fa["triton_fast"] == 0
    _say(f"false alarms: accurate {fa['accurate']}/200, triton_fast {fa['triton_fast']}/200")


def test_add4_fixed_inputs():
    """9.8: x = full(4096, 1 + 3 2^-9) -> bf16 -> fp32 sum. fixed_inputs=False: reported (certified fail expected, A1
    does not hold); fixed_inputs=True: passes with a bound >= 8."""
    x = torch.full((4096,), 1 + 3 * 2.0 ** -9)
    o = x.to(BF16).float().sum().double()
    S = no.sum(no.cast(no.shadow(x), "bf16"), 0, acc="fp32", out="fp32")
    r0 = check(o, S)
    with no.options(fixed_inputs=True):
        S1 = no.sum(no.cast(no.shadow(x), "bf16"), 0, acc="fp32", out="fp32")
    r1 = check(o, S1, fixed_inputs=True)
    B1 = float(S1.bound(fixed_inputs=True))
    assert r1["certified"]["verdict"] == "pass" and B1 >= 8
    assert r1["statistical"]["verdict"] == "inconclusive"
    _say(f"|o - v| = {abs(float(o - S.v)):.3f}; fixed_inputs=False: certified {r0['certified']['verdict']} "
         f"(B = {float(S.bound()):.3f}); fixed_inputs=True: certified {r1['certified']['verdict']} (B = {B1:.3f}), "
         f"statistical {r1['statistical']['verdict']}")


def _blocked_scan(x, blk=64):
    """fp32 blocked-tree scan with only adds: local sequential scans, exclusive scan of block totals, one add."""
    R, n = x.shape
    xb = x.reshape(R, n // blk, blk)
    local = np.cumsum(xb, axis=-1, dtype=np.float32)
    tot = local[..., -1]
    pre = np.concatenate([np.zeros((R, 1), np.float32), np.cumsum(tot, axis=-1, dtype=np.float32)[:, :-1]], -1)
    return (local + pre[..., None]).astype(np.float32).reshape(R, n)


@pytest.mark.slow
def test_add4_cumsum():
    """9.9: cumsum, n = 4096, fp32, sequential and blocked-tree orders, all data kinds: 0/200; tightness reported."""
    fa = dict(sequential=0, blocked=0)
    rat = dict(sequential=[], blocked=[])
    for t in range(200):
        x = gen(KINDS[t % 4], (8, 4096), 3000 + t).float()
        S = no.cumsum(no.shadow(x), -1, acc="fp32", out="fp32")
        xn = x.numpy()
        outs = dict(sequential=np.cumsum(xn, axis=-1, dtype=np.float32), blocked=_blocked_scan(xn))
        for k, o in outs.items():
            r = check_max(torch.from_numpy(o).double(), S)
            fa[k] += r["verdict"] != "pass"
            rat[k].append(r["details"]["max_ratio"])
    assert fa == dict(sequential=0, blocked=0)
    _say("false alarms " + ", ".join(f"{k} {v}/200" for k, v in fa.items()) + "; median max|o-v|/B " +
         ", ".join(f"{k} {statistics.median(v):.3f}" for k, v in rat.items()))
