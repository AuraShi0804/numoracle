"""Oracles of the mutation experiments (Task 2) and the per-run statistics the reports need.

Oracles (a run is flagged if any output of the subject fails):
  library       the library's own test tolerance (parsed from the pinned test files) vs the torch reference
  assert_close  torch.testing.assert_close defaults (by dtype) vs the torch reference
  atol=rtol=1e-2
  aiter         aiter #5031 derived-tolerance formula (p_aiter in oracle.py) vs the torch reference
  numoracle     one numoracle.check_kernel() over ALL outputs, with one certified delta budget
  numoracle-stat  the same report's per-output statistical layers ("fail" only), reported separately

Per run we also keep, for the tuned-tolerance baselines (computed after the run from these numbers, see report.py),
for two references r (torch in the kernel's dtype, and the float64 exact value v):
  f(t) = max_i (|o_i - r_i| - t |r_i|) on a grid of rtol values t   -> the run passes (atol, rtol=t) iff f(t) <= atol
  c    = max_i |o_i - r_i| / (1 + |r_i|)                            -> the run passes atol = rtol = c' iff c <= c'
both maximised over all outputs of the op (one tolerance per kernel x dtype applies to every output).
"""
import math

import numpy as np
import torch

from numoracle.check import certified_bound, check_kernel

ORACLES = ("library", "assert_close", "atol=rtol=1e-2", "aiter", "numoracle", "numoracle-stat")
TD = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
U = {"bf16": 2.0 ** -8, "fp16": 2.0 ** -11, "fp32": 2.0 ** -24}
AC_DEFAULT = {"bf16": (1e-5, 1.6e-2), "fp16": (1e-5, 1e-3), "fp32": (1e-5, 1.3e-6)}
TOL_REFS = ("torch", "exact")
RTOL_GRID = np.concatenate([[0.0], np.logspace(-9, 1, 161)])        # 16 points per decade, 1e-9 .. 10


def _close(o, r, atol, rtol, rel="ref"):
    """|o - r| <= atol + rtol |r| elementwise (rel="out": rtol |o|, as torch.allclose(reference, kernel) does); NaN fails
    unless both NaN. Returns (pass, worst index, excess)."""
    o, r = o.double(), r.double()
    bad_nan = torch.isnan(o) ^ torch.isnan(r)
    exc = (o - r).abs() - (atol + rtol * (r.abs() if rel == "ref" else o.abs()))
    exc = torch.where(torch.isnan(exc), torch.where(bad_nan, torch.full_like(exc, math.inf), torch.zeros_like(exc)), exc)
    i = int(exc.flatten().argmax())
    return bool((exc <= 0).all()), i, float(exc.flatten()[i])


def p_aiter(o, r, uc, uo, K):
    fin = r[torch.isfinite(r)].abs().double()
    M = float(fin.max()) if fin.numel() else 0.0
    e = math.floor(math.log2(M)) if M > 0 else 0
    R = max(uc, uo, K * U["fp32"])
    A = 2.0 ** e * max(uc, 2 * uo, K * U["fp32"])
    return _close(o, r, A, R)


def unravel(i, shape):
    idx = []
    for s in reversed(shape):
        idx.append(i % s)
        i //= s
    return tuple(reversed(idx))


def bits_equal(a, b):
    a, b = a.detach(), b.detach()
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _bias(o, S, B):
    """Mean over finite elements of (o - v) sign(v) / B: > 0 when the output is systematically too large in magnitude."""
    v = S.v
    ok = torch.isfinite(v) & torch.isfinite(o) & torch.isfinite(B) & (B > 0)
    if not bool(ok.any()):
        return math.nan
    return float(((o - v) * torch.sign(v) / B.clamp_min(1e-300))[ok].mean())


def evaluate(dt, K, outs, tref, nref, lib_tol):
    """Per output and oracle: pass flags + worst element. Returns (flags per oracle, details per output).
    K = reduction length (for the aiter formula); lib_tol = {dtype: (atol, rtol, source[, ref, rel])} of this op: ref =
    "torch" (default) or "exact" (the library test's reference is fp32 / exact), rel = what rtol multiplies ("ref" or
    "out"), as in the library's assertion. Numoracle uses one whole-kernel certified budget;
    statistical results remain per-output diagnostics, with no pooling of their samples.
    A dtype's library entry can also be {output: tolerance}; untested outputs remain n/a."""
    flags = {o: False for o in ORACLES}
    kernel_report = check_kernel({name: (o.double(), nref[name]) for name, o in outs.items()})
    budget = kernel_report["certified"]["details"]
    flags["numoracle"] = kernel_report["certified"]["verdict"] == "fail"
    det = {}
    for name, o in outs.items():
        r = tref[name]
        d = {}
        tol = lib_tol.get(dt)
        if isinstance(tol, dict):
            tol = tol.get(name)
        if tol:
            rl = nref[name].v.to(o.device) if (len(tol) > 3 and tol[3] == "exact") else r
            d["library"] = _close(o, rl, tol[0], tol[1], tol[4] if len(tol) > 4 else "ref")
        else:
            d["library"] = None
        d["assert_close"] = _close(o, r, *AC_DEFAULT[dt])
        d["atol=rtol=1e-2"] = _close(o, r, 1e-2, 1e-2)
        d["aiter"] = p_aiter(o, r, U["fp32"], U[dt], K)
        S = nref[name]
        ob = o.double()
        rep = kernel_report["outputs"][name]
        checks = rep["certified"]["details"]["checks"]
        cm = checks[0]["details"]
        rounded = [c for c in checks if c["check"] == "check_rounded"]
        stat = rep["statistical"]["details"]["checks"][0]["details"]
        B = certified_bound(S, delta=budget["delta"], N=budget["N_tot"])
        err = (ob - S.v).abs()
        ratio = torch.where(B > 0, err / B, torch.where(err > 0, math.inf, 0.0))
        ratio = torch.nan_to_num(ratio, nan=math.inf)
        i = int(ratio.flatten().argmax())
        d["numoracle"] = (rep["certified"]["verdict"] != "fail", i, float(ratio.flatten()[i]))  # inconclusive is not a flag
        d["numoracle-stat"] = (rep["statistical"]["verdict"] != "fail", i, rep["Z"])
        d["_nm"] = dict(ratio=cm["max_ratio"], Z=rep["Z"], stat=rep["statistical"]["verdict"], neff=stat["neff"],
                        cert=int(rep["certified"]["verdict"] == "pass"),
                        rounded="" if not rounded else int(rounded[0]["verdict"] == "pass"),
                        bias=_bias(ob, S, B), n=o.numel(), N_tot=budget["N_tot"],
                        kernel_M_int=budget["M_int"], lam=budget["lam"], delta=budget["delta"],
                        o=float(ob.flatten()[i]), v=float(S.v.flatten()[i]), B=float(B.flatten()[i]))
        d["_ref"] = r
        for orc in ORACLES:
            if orc != "numoracle" and d[orc] is not None and not d[orc][0]:
                flags[orc] = True
        det[name] = d
    for orc in ORACLES:
        if orc == "library" and not any(d["library"] is not None for d in det.values()):
            flags[orc] = None
    return flags, det


def _err(o, r):
    """|o - r| with non-finite handling: equal non-finite values (same inf, both NaN) count 0, any other non-finite 1 inf."""
    o, r = o.double(), r.double()
    e = (o - r).abs()
    same = (o == r) | (torch.isnan(o) & torch.isnan(r))
    bad = ~torch.isfinite(e)
    e = torch.where(bad, torch.where(same, torch.zeros_like(e), torch.full_like(e, math.inf)), e)
    a = torch.where(torch.isfinite(r), r.abs(), torch.zeros_like(r))
    return e.flatten(), a.flatten()


def tol_stats(outs, tref, nref, grid=RTOL_GRID, chunk=1 << 23):
    """Per run: f (len(TOL_REFS), len(grid)) float32 and c (len(TOL_REFS),) float64, maximised over all outputs."""
    f = np.full((len(TOL_REFS), len(grid)), -np.inf, dtype=np.float64)
    c = np.full(len(TOL_REFS), 0.0)
    for name, o in outs.items():
        for j, ref in enumerate(TOL_REFS):
            r = tref[name] if ref == "torch" else nref[name].v
            e, a = _err(o, r.to(o.device))
            if not bool(torch.isfinite(e).all()):
                f[j, :] = np.inf
                c[j] = np.inf
                continue
            c[j] = max(c[j], float((e / (1 + a)).max()) if e.numel() else 0.0)
            ef, af = e.float(), a.float()
            t = torch.tensor(grid, dtype=torch.float32, device=e.device)
            rows = max(1, chunk // len(grid))
            best = torch.full((len(grid),), -math.inf, dtype=torch.float32, device=e.device)
            for s in range(0, e.numel(), rows):
                blk = ef[s:s + rows, None] - af[s:s + rows, None] * t[None, :]
                best = torch.maximum(best, blk.amax(0))
            f[j] = np.maximum(f[j], best.double().cpu().numpy())
    return f.astype(np.float32), c
