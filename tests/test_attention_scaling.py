"""Addendum 4 section 8: statistical-layer detection of the bf16 softmax denominator inside attention as a function of
the number of units G (rows), 50 trials each. Target >= 80% at the largest G; otherwise the xfail stays and the curve is
the result."""
import statistics

import pytest
import torch

import numoracle.shadow as no
from numoracle import refs as R
from numoracle.check import check, check_moment
from tests.emulations import BF16, attn_emul, gen

L, d = 128, 80
SC = float(torch.tensor(1 / 80 ** 0.5).float())
CURVE = {}


def _curve():
    if CURVE:
        return CURVE
    print("\n    G (rows)   heads  stat detection  cert detection  median Z correct  median Z bug  correct FA (cert/stat)"
          "  | uniform model: detection, Z correct, Z bug")
    for H in (2, 8, 32, 128):
        det, cdet, Zc, Zb, fa, du, Zuc, Zub = 0, 0, [], [], 0, 0, [], []
        for t in range(50):
            q = gen(("gauss", "t3", "outlier")[t % 3], (1, H, L, d), 4000 + t).to(BF16)
            k = gen("gauss", (1, H, L, d), 5000 + t).to(BF16)
            v = gen("gauss", (1, H, L, d), 6000 + t).to(BF16)
            S = R.attention(no.shadow(q), no.shadow(k), no.shadow(v), SC)
            rc = check(attn_emul(q, k, v, SC).double(), S)
            rb = check(attn_emul(q, k, v, SC, denom="bf16").double(), S)
            fa += rc["certified"]["verdict"] != "pass" or rc["statistical"]["verdict"] == "fail"
            det += rb["statistical"]["verdict"] == "fail"
            cdet += rb["certified"]["verdict"] == "fail"
            Zc.append(rc["Z"]); Zb.append(rb["Z"])
            mu_c = check_moment(attn_emul(q, k, v, SC).double(), S, model="uniform")
            mu_b = check_moment(attn_emul(q, k, v, SC, denom="bf16").double(), S, model="uniform")
            du += mu_b["verdict"] in ("fail", "assumption_violation")
            Zuc.append(mu_c["details"]["Z"]); Zub.append(mu_b["details"]["Z"])
        G = H * L
        CURVE[G] = dict(det=det / 50, cert=cdet / 50, Zc=statistics.median(Zc), Zb=statistics.median(Zb), fa=fa,
                        det_u=du / 50, Zuc=statistics.median(Zuc), Zub=statistics.median(Zub))
        print(f"    {G:8d} {H:7d} {det / 50:15.0%} {cdet / 50:15.0%} {CURVE[G]['Zc']:17.3f} {CURVE[G]['Zb']:13.3f} {fa:12d}/50"
              f"  | {du / 50:8.0%} {CURVE[G]['Zuc']:9.3f} {CURVE[G]['Zub']:9.3f}")
    return CURVE


@pytest.mark.slow
def test_attention_scaling_no_false_alarms():
    assert all(r["fa"] == 0 for r in _curve().values())


@pytest.mark.slow
@pytest.mark.xfail(strict=False, reason="target >= 80% statistical detection at G = 16384 (reported curve)")
def test_attention_scaling_detection():
    assert _curve()[16384]["det"] >= 0.8
