"""Missed-bug diagnostics for the two Task 1 cases the statistical layer misses (Item 2 of the 2a review):
E2M1 truncation in NVFP4 / MXFP4 GEMMs and the bf16 softmax denominator in attention. Uses the CPU emulations of the
Task 1 acceptance suite (tests/acceptance.py), same seeds and data kinds.

    python -m experiments.missed_diag_task1 [n_trials] > results/missed_diag_task1.md
"""
import math
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from numoracle.check import check                                 # noqa: E402
from tests import acceptance as A                                 # noqa: E402
from tests.emulations import KINDS                                # noqa: E402

CASES = [  # (builder, op, correct variant, bug variant, what changed)
    (A._fp4, "nvfp4_gemm (accuracy)", "fp32 acc", "BUG E2M1 rounding truncates",
     "activations quantised to E2M1 with round-toward-zero instead of round-to-nearest (NVFP4, 16-element blocks)"),
    (A._fp4, "mxfp4_gemm (accuracy)", "fp32 acc", "BUG E2M1 rounding truncates",
     "same, MXFP4 (32-element blocks, E8M0 scales)"),
    (A._attention, "attention", "flash numerics (P bf16)", "BUG bf16 softmax denominator",
     "softmax row sum l accumulated and kept in bf16 instead of fp32"),
]


def _stats(o, S):
    o = o.double()
    rep = check(o, S)
    B = S.bound()
    v = S.v
    ok = torch.isfinite(v) & torch.isfinite(o) & (B > 0)
    bias = float(((o - v) * torch.sign(v) / B.clamp_min(1e-300))[ok].mean())
    st = rep["statistical"]["details"]["checks"][0]["details"]
    return dict(ratio=rep["ratio"], cert=rep["certified"]["verdict"] == "pass", Z=rep["Z"], neff=st["neff"],
                tau=st["tau"], stat=rep["statistical"]["verdict"], bias=bias)


def _med(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return statistics.median(xs) if xs else math.nan


def main(n_trials=200):
    rows = []
    for builder, op, cor, bug, what in CASES:
        res = {"c": [], "b": []}
        for t in range(n_trials):
            dk = KINDS[t % len(KINDS)]
            for name, S, var in builder(10_000 + 97 * t, dk):
                if name != op:
                    continue
                res["c"].append(_stats(var[cor][1], S))
                res["b"].append(_stats(var[bug][1], S))
        rows.append((op, bug, what, res))
    print("| bug | change | runs | ratio med / max (bug) | ratio med / max (correct) | same-sign bug / correct | "
          "share bias > 0 (bug) | bias med bug / correct | Z med bug / correct | tau | neff | certified fails | stat fails |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for op, bug, what, res in rows:
        def agg(rs):
            r = [x["ratio"] for x in rs]
            pos = sum(x["bias"] > 0 for x in rs) / len(rs)
            return dict(rmed=_med(r), rmax=max(r), same=max(pos, 1 - pos), pos=pos, Z=_med([x["Z"] for x in rs]),
                        bias=_med([x["bias"] for x in rs]),
                        tau=_med([x["tau"] for x in rs]), neff=_med([x["neff"] for x in rs]),
                        cert=sum(not x["cert"] for x in rs), stat=sum(x["stat"] == "fail" for x in rs), n=len(rs))
        b, c = agg(res["b"]), agg(res["c"])
        print(f"| {op}: {bug} | {what} | {b['n']} | {b['rmed']:.3g} / {b['rmax']:.3g} | {c['rmed']:.3g} / {c['rmax']:.3g} | "
              f"{b['same']:.2f} / {c['same']:.2f} | {b['pos']:.2f} | {b['bias']:.3g} / {c['bias']:.3g} | {b['Z']:.3g} / {c['Z']:.3g} | "
              f"{b['tau']:.3g} | "
              f"{b['neff']:.0f} | {b['cert']}/{b['n']} | {b['stat']}/{b['n']} |")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
