"""Main-spec acceptance suite as pytest assertions (tables are printed with `pytest -s`).

ACCEPT_TRIALS (default 200) sets the number of random trials per reference op.
Addendum 4 section 8: fp8_gemm (accuracy) tightness >= 0.1 is required. NVFP4/MXFP4 accuracy tightness also stays
>= 0.1 as a normal regression assertion: Addendum 4 commit 3b0c93b already met these former targets (historical
results/cpu_tests.txt: 0.224 / 0.250), confirmed again on the 8N code. Only the still-unmet "E2M1 rounding truncates"
statistical detection >= 80% remains a reported target (xfail(strict=False)).
The bf16 softmax denominator inside attention stays xfail (see tests/test_attention_scaling.py for the G curve).
"""
import os

import pytest
import torch

from tests import acceptance as A

N = int(os.environ.get("ACCEPT_TRIALS", "200"))
ORACLE_KINDS = ("gauss", "t3", "outlier")          # the data kinds oracle.py measured sensitivity on

INSENSITIVE = {("attention", "BUG bf16 softmax denominator")}


@pytest.fixture(scope="module")
def recs():
    r = A.run(N)
    A.summarize(r)
    return r


def _keys(recs, kind):
    return [k for k, rs in recs.items() if rs[0]["kind"] == kind]


@pytest.fixture(scope="module")
def swiglu_tail_reports():
    """Seeded independent tail inputs replay COUNTEREXAMPLE_1 without the t3 RNG."""
    rng = torch.Generator().manual_seed(20261005)
    a = (-89.0 - 2 * torch.rand(256, generator=rng)).to(torch.bfloat16)
    b = (0.5 + torch.rand(256, generator=rng)).to(torch.bfloat16)
    g = (0.5 + torch.rand(256, generator=rng)).to(torch.bfloat16)
    with A.no.options(profile="accurate", fixed_inputs=False):
        af = a.float().requires_grad_(True)
        (A.F.silu(af) * b.float() * g.float()).sum().backward()
        da, db = A.swiglu_bwd_liger(a.float(), b.float(), g.float())
        sy = A.R.swiglu(A.S_(a), A.S_(b))
        sda, sdb = A.R.swiglu_bwd(A.S_(a), A.S_(b), A.S_(g))
        cases = [("F.silu", A.F.silu(a.float()) * b.float(), sy),
                 ("a*sigmoid(a)", a.float() * torch.sigmoid(a.float()) * b.float(), sy),
                 ("Liger da", da, sda), ("autograd da", af.grad, sda), ("Liger db", db, sdb)]
        return {name: A.check(out.to(torch.bfloat16), ref) for name, out, ref in cases}


def test_soundness_certified(recs, swiglu_tail_reports):
    """Certified layer: 0 false alarms on every correct emulation."""
    bad = {f"{op} / {v}": sum(r["cert"] != "pass" for r in recs[(op, v)]) for op, v in _keys(recs, "correct")}
    bad.update({f"tail / {name}": rep["certified"]["verdict"] != "pass" for name, rep in swiglu_tail_reports.items()})
    assert all(n == 0 for n in bad.values()), {k: n for k, n in bad.items() if n}


def test_soundness_statistical(recs, swiglu_tail_reports):
    """Statistical layer (main spec: the moment test never fails on correct emulations)."""
    bad = {f"{op} / {v}": sum(r["stat"] == "fail" for r in recs[(op, v)]) for op, v in _keys(recs, "correct")}
    bad.update({f"tail / {name}": rep["statistical"]["verdict"] == "fail" for name, rep in swiglu_tail_reports.items()})
    assert all(n == 0 for n in bad.values()), {k: n for k, n in bad.items() if n}


def _ops():
    return ["gemm", "gemm_colscale", "fp8_gemm_tensor (parity)", "fp8_gemm_tensor (accuracy)", "fp8_gemm_row (parity)",
            "fp8_gemm_row (accuracy)", "nvfp4_gemm (accuracy)", "mxfp4_gemm (accuracy)", "rmsnorm", "layernorm",
            "rmsnorm_fp8_quant", "softmax", "attention", "geglu_tanh fwd", "geglu_tanh bwd (da)", "geglu_tanh bwd (db)",
            "swiglu fwd", "swiglu bwd (da)", "swiglu bwd (db)", "cross_entropy", "rope"]


@pytest.mark.parametrize("op", _ops())
def test_tightness(recs, op):
    rs = [r for (o, v), rr in recs.items() if o == op for r in rr if r["kind"] == "correct"]
    med = A._med([r["ratio"] for r in rs])
    need = 0.1 if op in A.SINGLE else 0.03
    assert med >= need, f"median max(|o-v|/B) = {med:.4f} < {need}"


REQUIRED = [("gemm", "BUG truncating output cast"), ("gemm_colscale", "BUG scale applied in bf16 (tokenspeed)"),
            ("fp8_gemm_tensor (parity)", "BUG scales applied in bf16 (tokenspeed)"),
            ("fp8_gemm_tensor (parity)", "BUG fp16 accumulator across 128-wide tiles"),
            ("fp8_gemm_row (parity)", "BUG scales applied in bf16 (tokenspeed)"),
            ("fp8_gemm_row (parity)", "BUG fp16 accumulator across 128-wide tiles"),
            ("softmax", "BUG bf16 softmax denominator"), ("attention", "BUG P stored as fp8"),
            ("attention", "BUG bf16 softmax denominator")]


@pytest.mark.parametrize("op,bug", [pytest.param(*k, marks=pytest.mark.xfail(strict=True, reason="legal bf16 rounding of P "
                                                                             "admits errors of the same size; moment denominator sums "
                                                                             "sqrt(V) over components"))
                                    if k in INSENSITIVE else k for k in REQUIRED])
def test_sensitivity_required(recs, op, bug):
    """Seeded bugs fail check() (either layer) in >= 90% of trials on the data kinds oracle.py used."""
    rs = [r for r in recs[(op, bug)] if r["data"] in ORACLE_KINDS]
    rate = sum(r["cert"] == "fail" or r["stat"] == "fail" for r in rs) / len(rs)
    assert rate >= 0.9, f"detection {rate:.0%}"


@pytest.mark.xfail(strict=False, reason="reported target (Addendum 4 section 8), not required")
@pytest.mark.parametrize("op", ["nvfp4_gemm (accuracy)", "mxfp4_gemm (accuracy)"])
def test_target_e2m1_truncation_statistical(recs, op):
    """'E2M1 rounding truncates' in accuracy mode detected by the statistical layer in >= 80% (gauss/t3/outlier)."""
    rs = [r for r in recs[(op, "BUG E2M1 rounding truncates")] if r["data"] in ORACLE_KINDS]
    rate = sum(r["stat"] == "fail" for r in rs) / len(rs)
    print(f"\n    {op}: statistical detection of E2M1 truncation {rate:.0%} (target 80%)", end="")
    assert rate >= 0.8
