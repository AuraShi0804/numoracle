"""summary.md for a mutation-testing run, rebuilt from the saved data (no GPU needed):

    python -m experiments.report --out results/            # Liger (Task 2a)
    python -m experiments.report --out results/vllm_ssd    # vLLM SSD (Task 2b)

Reads meta.json, runs.csv, outputs.csv, tolstats.npz, mutants.json, audit.csv written by experiments.mutation.

Tuned-tolerance baselines (one atol/rtol per kernel x dtype, applied to every output of the op), each against two
references r: the torch implementation in the kernel's dtype ("torch") and the float64 exact value ("exact"):
  tuned-post  post-hoc optimum: for every rtol t on the grid, atol(t) = smallest value with zero false alarms on ALL correct
              runs of the main phase; per kernel x dtype the point (atol(t), t) that kills the most mutants (chosen jointly
              over the dtypes of an op) -> an upper bound for any fixed tolerance with zero false alarms
  tuned-diag  atol = rtol = c, c = smallest value with zero false alarms on all correct main runs (no mutant information)
  tuned-fair  atol = rtol = c, c tuned on the tune phase only (gauss data, first shape, 10 extra seeds), then applied to
              the main phase (all data kinds, shapes and seeds; none of them used for tuning)
"""
import argparse
import csv
import itertools
import json
import math
import os
import statistics
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from experiments.oracles import ORACLES                            # noqa: E402
from experiments.stats import fmt_p, fmt_rate, mcnemar_exact, pct, wilson  # noqa: E402

FAULTS = ("M1", "M2", "M3", "M4", "M5", "M6", "M7")
TOL_ORACLES = ("tuned-post/torch", "tuned-post/exact", "tuned-diag/torch", "tuned-diag/exact",
               "tuned-fair/torch", "tuned-fair/exact")
BASELINES = ("library", "assert_close", "atol=rtol=1e-2", "aiter")


def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def _med(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return statistics.median(xs) if xs else math.nan


def _g(x, f="{:.3g}"):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f.format(x)


class Data:
    def __init__(self, out):
        self.out = out
        with open(os.path.join(out, "meta.json")) as f:
            self.meta = json.load(f)
        self.runs = _read_csv(os.path.join(out, "runs.csv"))
        for r in self.runs:
            r["run_id"] = int(r["run_id"])
        self.outputs = defaultdict(dict)                      # run_id -> output -> row
        for o in _read_csv(os.path.join(out, "outputs.csv")):
            self.outputs[int(o["run_id"])][o["output"]] = o
        with open(os.path.join(out, "mutants.json")) as f:
            self.mutants = json.load(f)
        self.mdesc = {(m["op"], m["name"]): m for m in self.mutants}
        self.audit = _read_csv(os.path.join(out, "audit.csv"))
        tp = os.path.join(out, "tolstats.npz")
        self.tol = np.load(tp) if os.path.exists(tp) else None
        self.ok = [r for r in self.runs if r["status"] == "ok"]
        # instance -> variant -> run
        self.inst = defaultdict(dict)
        for r in self.runs:
            self.inst[self.ikey(r)][r["variant"]] = r
        # oracle flags per run_id (None = not applicable / crashed)
        self.flags = {orc: {} for orc in ORACLES}
        for r in self.runs:
            for orc in ORACLES:
                v = r.get(orc, "")
                self.flags[orc][r["run_id"]] = None if (r["status"] != "ok" or v == "") else bool(int(v))
        self.oracles = list(ORACLES)
        self.tol_choice = {}
        # extra tolerance oracles of some subjects (vLLM SSD: library@base, test@fix, test@base): run_id -> name -> flag
        self.extra = {}
        for r in self.runs:
            if r.get("extra") and r["status"] == "ok":
                self.extra[r["run_id"]] = {kv.split("=")[0]: bool(int(kv.split("=")[1])) for kv in r["extra"].split(";")}
        self.extra_names = list(self.meta.get("extra_oracles", []))

    def flag(self, orc, rid):
        if orc in self.flags:
            return self.flags[orc].get(rid)
        return self.extra.get(rid, {}).get(orc)

    def tune_shape(self, op):
        lab = self.meta.get("shape_labels", {}).get(op)
        return lab[0] if lab else "x".join(map(str, self.meta["shapes"][op][0]))

    @staticmethod
    def ikey(r):
        return (r["phase"], r["subject"], r["dtype"], r["shape"], r["seed"], r["data"], r.get("config", "default"))

    def base(self, r):
        b = self.inst[self.ikey(r)].get("correct")
        return b if (b is not None and b["status"] == "ok") else None

    def sel(self, phase=None, kind=None, op=None, dt=None):
        return [r for r in self.ok if (phase is None or r["phase"] == phase) and (kind is None or r["kind"] == kind)
                and (op is None or r["subject"] == op) and (dt is None or r["dtype"] == dt)]

    def rate(self, rs, orc):
        v = [self.flags[orc].get(r["run_id"]) for r in rs]
        v = [x for x in v if x is not None]
        return sum(v), len(v)

    def kills(self, phase, orc, kinds=("mutant",)):
        """(op, variant) -> killed by orc in this phase (flags the variant, passes the correct kernel, same instance)."""
        out = {}
        for r in self.ok:
            if r["phase"] != phase or r["kind"] not in kinds:
                continue
            key = (r["subject"], r["variant"])
            out.setdefault(key, False)
            b = self.base(r)
            if b is None:
                continue
            if self.flags[orc].get(r["run_id"]) and self.flags[orc].get(b["run_id"]) is False:
                out[key] = True
        return out

    def effective(self, phase="main"):
        """(op, name, operator) of mutants that ran in this phase and changed an output bit on some run; and the inert set."""
        ident = defaultdict(list)
        seen = set()
        for r in self.ok:
            if r["phase"] == phase and r["kind"] == "mutant":
                seen.add((r["subject"], r["variant"]))
                if r.get("identical", "") != "":
                    ident[(r["subject"], r["variant"])].append(int(r["identical"]))
        inert = {k for k, v in ident.items() if v and all(v)}
        eff = sorted((op, n, self.mdesc.get((op, n), {}).get("operator", "?")) for op, n in seen if (op, n) not in inert)
        return eff, inert, seen


# ---------------------------------------------------------------------------- library baseline from stored statistics
def _f_bounds(Fr, grid, t):
    """Bounds of f(t) = max_i(|o_i - r_i| - t |r_i|) from its values on the grid: f is convex and nonincreasing in t, so
    between grid points the chord bounds it from above and the neighbouring secants' extensions from below."""
    j = int(np.searchsorted(grid, t))
    for k in (j - 1, j):
        if 0 <= k < len(grid) and math.isclose(grid[k], t, rel_tol=1e-9, abs_tol=1e-300):
            return float(Fr[k]), float(Fr[k])
    if j == 0 or j >= len(grid):
        return -math.inf, math.inf
    g0, g1, f0, f1 = grid[j - 1], grid[j], float(Fr[j - 1]), float(Fr[j])
    if not (math.isfinite(f0) and math.isfinite(f1)):
        return f1, f0
    upper = f0 + (t - g0) / (g1 - g0) * (f1 - f0)
    lower = f1
    if j - 2 >= 0 and math.isfinite(float(Fr[j - 2])):
        lower = max(lower, f0 + (t - g0) * (f0 - float(Fr[j - 2])) / (g0 - grid[j - 2]))
    if j + 1 < len(grid) and math.isfinite(float(Fr[j + 1])):
        lower = max(lower, f1 - (g1 - t) * (float(Fr[j + 1]) - f1) / (grid[j + 1] - g1))
    return lower, upper


def lib_flag_from_stats(Fr, grid, atol, rtol, rel):
    """Library verdict of one run from its stored f on the grid: True = flagged, False = passes, None = undetermined.
    rel="ref": pass iff f(rtol) <= atol. rel="out" (rtol |o|): |o| lies in |r| -+ |o - r|, so the run passes if
    (1 + rtol) f(rtol / (1 + rtol)) <= atol and fails if (1 - rtol) f(rtol / (1 - rtol)) > atol."""
    if rel == "ref":
        lo, up = _f_bounds(Fr, grid, rtol)
        return False if up <= atol else True if lo > atol else None
    lo, up = _f_bounds(Fr, grid, rtol / (1 + rtol))
    if (1 + rtol) * up <= atol:
        return False
    if rtol < 1:
        lo, up = _f_bounds(Fr, grid, rtol / (1 - rtol))
        if (1 - rtol) * lo > atol:
            return True
    return None


def recompute_library(D):
    """Liger runs made before the hand-checked tolerance table: recompute the library flags from tolstats.npz."""
    if D.meta.get("subject") != "liger" or D.tol is None:
        return
    from experiments.liger_subjects import LIB_TOL, library_tolerances
    new = library_tolerances()
    old = D.meta.get("lib_tol", {})
    norm = lambda t: {op: {dt: [float(v[0]), float(v[1])] + list(v[3:5]) for dt, v in d.items()} for op, d in t.items()}
    if norm(old) == norm(new) and D.meta.get("lib_tol_doc"):
        return
    F, grid = D.tol["f"], D.tol["grid"]
    if F.shape[0] != len(D.runs):
        return
    fl, und, changed = {}, 0, 0
    for r in D.runs:
        rid = r["run_id"]
        t = new.get(r["subject"], {}).get(r["dtype"])
        j = 0 if (t and t[3] == "torch") else 1
        if r["status"] != "ok" or not t or np.isnan(F[rid, j]).all():
            fl[rid] = None
        else:
            v = lib_flag_from_stats(F[rid, j].astype(np.float64), grid, t[0], t[1], t[4])
            if v is None:                         # undetermined: resolved in the library's favour
                und += 1
                v = r["kind"] not in ("correct", "equivalent")
            fl[rid] = v
        changed += fl[rid] != D.flags["library"].get(rid)
    D.flags["library"] = fl
    D.meta["lib_tol_old"] = old
    D.meta["lib_tol"] = {op: {dt: list(v) for dt, v in d.items()} for op, d in new.items()}
    D.meta["lib_tol_doc"] = {op: {k: v for k, v in d.items() if k != "tol"} for op, d in LIB_TOL.items()}
    D.lib_note = (f"library flags recomputed from the stored tolerance statistics (tolstats.npz) with the hand-checked "
                  f"tolerances below: {changed} of {len(D.runs)} runs changed; {und} runs undetermined between grid "
                  f"points, resolved in the library's favour (pass on correct / equivalent runs, flag on mutants)")


# ---------------------------------------------------------------------------- tuned-tolerance baselines
def add_tolerance_oracles(D):
    if D.tol is None:
        return
    F, C = D.tol["f"], D.tol["c"]
    if F.shape[0] != len(D.runs) or not np.isfinite(F).any():
        return
    grid = D.tol["grid"]
    eff, _, _ = D.effective("main")
    eff_by_op = defaultdict(list)
    for op, n, _ in eff:
        eff_by_op[op].append(n)
    ops = D.meta["ops"]
    dtypes = D.meta["dtypes"]
    for j, ref in enumerate(("torch", "exact")):
        post, diag, fair = {}, {}, {}
        for op in ops:
            names = eff_by_op[op]
            options = {}
            for dt in dtypes:
                cor = [r["run_id"] for r in D.sel("main", "correct", op, dt)]
                if not cor:
                    continue
                Fc = F[cor, j, :].astype(np.float64)
                fstar = np.nanmax(np.where(np.isnan(Fc), -np.inf, Fc), axis=0)
                atol = np.maximum(fstar, 0.0)
                cc = C[cor, j]
                diag[(op, dt)] = float(np.nanmax(cc)) if np.isfinite(cc).any() else math.inf
                tune = [r["run_id"] for r in D.sel("tune", "correct", op, dt)]
                if tune:
                    ct = C[tune, j]
                    fair[(op, dt)] = float(np.nanmax(ct)) if np.isfinite(ct).any() else math.inf
                # kill sets of every grid point
                masks = np.zeros(len(grid), dtype=object)
                masks[:] = 0
                fa_eq = np.zeros(len(grid), dtype=np.int64)
                hits = np.zeros(len(grid), dtype=np.int64)
                for r in D.sel("main", "mutant", op, dt):
                    if r["variant"] not in names or D.base(r) is None:
                        continue
                    fl = F[r["run_id"], j, :] > atol
                    bit = 1 << names.index(r["variant"])
                    for t in np.nonzero(fl)[0]:
                        masks[t] |= bit
                    hits += fl
                for r in D.sel("main", "equivalent", op, dt):
                    fa_eq += F[r["run_id"], j, :] > atol
                best = {}
                for t in range(len(grid)):
                    k = int(masks[t])
                    cand = (fa_eq[t], -hits[t], t)
                    if k not in best or cand < best[k]:
                        best[k] = cand
                options[dt] = (atol, best)
            dts = list(options)
            if not dts:
                continue
            choices = [list(options[dt][1].items()) for dt in dts]
            n_comb = math.prod(len(c) for c in choices)
            best_combo, best_key = None, None
            if n_comb <= 2_000_000:
                for combo in itertools.product(*choices):
                    u = 0
                    for m, _ in combo:
                        u |= m
                    key = (bin(u).count("1"), -sum(c[0] for _, c in combo), -sum(c[1] for _, c in combo))
                    if best_key is None or key > best_key:
                        best_key, best_combo = key, combo
            else:                                            # greedy fallback (never needed so far)
                best_combo = tuple(max(ch, key=lambda mc: (bin(mc[0]).count("1"), -mc[1][0])) for ch in choices)
            for dt, (m, cand) in zip(dts, best_combo):
                t = cand[2]
                post[(op, dt)] = (float(options[dt][0][t]), int(t))
        D.tol_choice[ref] = dict(post=post, diag=diag, fair=fair, grid=grid)
    for orc in TOL_ORACLES:
        name, ref = orc.split("/")
        j = ("torch", "exact").index(ref)
        rule = name.split("-")[1]
        tab = D.tol_choice[ref][rule]
        fl = {}
        for r in D.runs:
            key = (r["subject"], r["dtype"])
            rid = r["run_id"]
            if r["status"] != "ok" or np.isnan(F[rid, j]).all() or key not in tab:
                fl[rid] = None
            elif rule == "post":
                atol, t = tab[key]
                fl[rid] = bool(F[rid, j, t] > atol)
            else:
                fl[rid] = bool(C[rid, j] > tab[key])
        D.flags[orc] = fl
        D.oracles.append(orc)


# ---------------------------------------------------------------------------- sections
def sec_header(D, L):
    m = D.meta
    n_ok = len(D.ok)
    main = [r for r in D.runs if r["phase"] == "main"]
    L += [f"# {m['title']}", ""]
    L += ["- " + "; ".join(f"{k} commit {v}" for k, v in m["commits"].items()) + f"; this repo commit {m['repo_commit']}",
          f"- device {m['device']}{' (Triton CPU interpreter)' if m.get('interpreter') else ''}; torch {m['torch']}; "
          f"triton {m['triton']}; python {m['python']}",
          f"- ops {', '.join(m['ops'])}; dtypes {', '.join(m['dtypes'])}; shapes/op {m['n_shapes']}; main seeds completed "
          f"{m['done']['main']}/{m['seeds']} (data kind per seed: {', '.join(m['kinds'])} in turn); tune seeds "
          f"{m['done']['tune']}; degenerate-row seeds {m['done']['degen']} ({', '.join(m['degen_ops']) or 'none'}); "
          + (f"probe seeds {m['done'].get('probe', 0)}; " if m.get("probe_shapes") else "")
          + f"runs {len(D.runs)} (main {len(main)}; {len(D.runs) - n_ok} crashed); elapsed {m['elapsed_min']:.1f} min",
          f"- config: {m['config']}",
          f"- numoracle profiles: {m['profiles']}"]
    for note in m.get("notes", []):
        L.append(f"- {note}")
    for s in m.get("stopped", []):
        L.append(f"- WARNING: {s}")
    L += ["- kill: a mutant is killed by an oracle if on some instance the oracle flags the mutant and passes the correct "
          "kernel on the same instance; crashed runs are excluded. Rates: k/n (%, Wilson 95% CI)", ""]
    if m.get("lib_tol_table"):
        L += ["## Library tolerances (parsed from the test files of both commits; they depend on dtype and shape)", "",
              "library = post-fix tolerance on every output element; library@base = pre-fix tolerance on every element; "
              "test@fix / test@base = the tolerance on the elements the test actually compares (single example: last time "
              "step of y and last head of the final states; continuous batching: head 0, headdim 0 of y).", "",
              "| op | shape | phase | dtype | post-fix atol, rtol | source | pre-fix atol, rtol | source |",
              "|---|---|---|---|---|---|---|---|"]
        for row in m["lib_tol_table"]:
            op, lab, ph, dt, a, r, src, ab, rb, srcb = row
            L.append(f"| {op} | {lab} | {ph} | {dt} | {_g(a, '{}')}, {_g(r, '{}')} | {src} | {_g(ab, '{}')}, {_g(rb, '{}')} "
                     f"| {srcb} |")
        L.append("")
        return
    doc = m.get("lib_tol_doc") or {}
    L += ["## Library tolerances (the pinned test files, checked by hand)", ""]
    if getattr(D, "lib_note", None):
        L += ["- " + D.lib_note, ""]
    L += ["| op | dtype | atol | rtol | value at (file:line) | test | reference | rtol multiplies |", "|---|---|---|---|---|---|---|---|"]
    for op in m["ops"]:
        for dt in m["dtypes"]:
            t = m["lib_tol"].get(op, {}).get(dt)
            dd = doc.get(op, {})
            if isinstance(t, dict):
                for name, tol in t.items():
                    L.append(f"| {op} / {name} | {dt} | {tol[0]:g} | {tol[1]:g} | {tol[2]} | "
                             f"{dd.get('test', '')} | {dd.get('reference', 'torch')} | reference |")
                continue
            if t:
                L.append(f"| {op} | {dt} | {t[0]:g} | {t[1]:g} | {t[2].split(' ')[0]} | {dd.get('test', '')} | "
                         f"{dd.get('reference', 'torch, input dtype')} | {'kernel output' if len(t) > 4 and t[4] == 'out' else 'reference'} |")
            else:
                library = 'Unsloth' if m.get('subject') == 'unsloth' else 'Liger'
                L.append(f"| {op} | {dt} | - | - | {library} 未测 (not tested by {library}) | {dd.get('test', '')} | | |")
    notes = [f"- {op}: {dd['note']}" for op, dd in doc.items() if dd.get("note") and op in m["ops"]]
    checks = [f"- {op}: {dd['check']}; outputs {dd['outputs']}" for op, dd in doc.items() if dd.get("check") and op in m["ops"]]
    if notes or checks:
        L += [""] + notes + checks
    L.append("")


def sec_false_alarms(D, L, phase="main", title="False alarms (main phase)"):
    L += [f"## {title}", "", "| oracle | correct kernels | equivalent mutants |", "|---|---|---|"]
    for orc in D.oracles:
        a = D.rate(D.sel(phase, "correct"), orc)
        b = D.rate(D.sel(phase, "equivalent"), orc)
        if a[1] == 0 and b[1] == 0:
            continue
        L.append(f"| {orc} | {fmt_rate(*a)} | {fmt_rate(*b)} |")
    L.append("")


def sec_fa_by_op(D, L):
    orcs = [o for o in D.oracles if not o.startswith("tuned-post") and not o.startswith("tuned-diag")]
    L += ["False alarms on correct kernels by op and dtype (flagged runs / runs; tuned-post and tuned-diag are 0 by "
          "construction)", "", "| op | dtype | " + " | ".join(orcs) + " |", "|---|---|" + "---|" * len(orcs)]
    for op in D.meta["ops"]:
        for dt in D.meta["dtypes"]:
            rs = D.sel("main", "correct", op, dt)
            cells = []
            for orc in orcs:
                k, n = D.rate(rs, orc)
                cells.append(f"{k}/{n}" if n else "n/a")
            L.append(f"| {op} | {dt} | " + " | ".join(cells) + " |")
    L.append("")


def sec_kills(D, L):
    eff, inert, seen = D.effective("main")
    K = {orc: D.kills("main", orc) for orc in D.oracles}
    D.K = K
    D.eff = eff
    orig = list(ORACLES)
    L += ["## Kill rate per mutation operator (main phase; mutants killed / mutants with an observable effect)", "",
          "n = mutants that ran and changed at least one output bit on some run; inert = ran but were bit-identical to "
          "the correct kernel on every run (excluded from n)", "",
          "| operator | n | inert | " + " | ".join(orig) + " |", "|---|---|---|" + "---|" * len(orig)]
    for opr in FAULTS:
        ms = [(op, n) for op, n, o in eff if o == opr]
        ni = sum(1 for op, n in seen if (op, n) in inert and D.mdesc.get((op, n), {}).get("operator") == opr)
        if not ms and not ni:
            continue
        cells = []
        for orc in orig:
            k = sum(K[orc].get(x, False) for x in ms)
            lo, hi = wilson(k, len(ms))
            cells.append(f"{k}/{len(ms)} ({100 * lo:.0f}-{100 * hi:.0f}%)" if ms else "-")
        L.append(f"| {opr} | {len(ms)} | {ni} | " + " | ".join(cells) + " |")
    L += ["", "Inert mutants: " + (", ".join(f"{op} {n}" for op, n in sorted(inert)) or "none"), ""]
    keys = [(op, n) for op, n, _ in eff]
    L += ["### All mutants: kill rate and paired comparison with numoracle (certified)", "",
          f"{len(keys)} mutants with an observable effect. only-nm / only-other = mutants killed by numoracle and not by the "
          "other oracle / the reverse; p = exact McNemar test on these discordant pairs.", "",
          "| oracle | killed | only-nm | only-other | McNemar p |", "|---|---|---|---|---|"]
    nm = {k for k in keys if K["numoracle"].get(k)}
    for orc in D.oracles:
        ko = {k for k in keys if K[orc].get(k)}
        if orc == "numoracle":
            L.append(f"| **numoracle** | **{fmt_rate(len(ko), len(keys))}** | | | |")
            continue
        b, c = len(nm - ko), len(ko - nm)
        L.append(f"| {orc} | {fmt_rate(len(ko), len(keys))} | {b} | {c} | {fmt_p(mcnemar_exact(b, c))} |")
    L.append("")
    L += ["## Per-run detection rate on mutants with an observable effect, by dtype (fraction of mutant runs flagged)", "",
          "| dtype | runs | " + " | ".join(orig) + " |", "|---|---|" + "---|" * len(orig)]
    effset = set(keys)
    for dt in D.meta["dtypes"]:
        rs = [r for r in D.sel("main", "mutant", dt=dt) if (r["subject"], r["variant"]) in effset]
        cells = []
        for orc in orig:
            k, n = D.rate(rs, orc)
            lo, hi = wilson(k, n)
            cells.append(f"{pct(k / n, 0) if n else 'n/a'} ({100 * lo:.0f}-{100 * hi:.0f})" if n else "n/a")
        L.append(f"| {dt} | {len(rs)} | " + " | ".join(cells) + " |")
    L.append("")
    others = set(BASELINES)
    only_nm = sorted(k for k in keys if K["numoracle"].get(k) and not any(K[o].get(k) for o in others))
    not_nm = sorted(k for k in keys if not K["numoracle"].get(k) and any(K[o].get(k) for o in others))
    L += ["## Mutants killed by numoracle but by none of " + ", ".join(BASELINES), ""]
    L += [f"- {op} {n}: {D.mdesc.get((op, n), {}).get('desc', '')}" for op, n in only_nm] or ["- none"]
    L += ["", "## Mutants killed by one of " + ", ".join(BASELINES) + " but not by numoracle (certified)", ""]
    L += [f"- {op} {n}: " + ", ".join(o for o in D.oracles if K[o].get((op, n))) for op, n in not_nm] or ["- none"]
    surv = [k for k in keys if not any(K[o].get(k) for o in ORACLES)]
    L += ["", "## Mutants with an observable effect that none of the six fixed oracles killed", ""]
    for op, n in surv:
        rs = [r for r in D.sel("main", "mutant", op) if r["variant"] == n]
        L.append(f"- {op} {n}: max |o - v| / B = {max(_f(r['nm_ratio']) for r in rs):.3g}, max Z = "
                 f"{max(_f(r['nm_Z']) for r in rs):.3g}; tuned: "
                 + (", ".join(o for o in TOL_ORACLES if o in K and K[o].get((op, n))) or "none"))
    if not surv:
        L.append("- none")
    # crashes
    tot, crashed = defaultdict(int), defaultdict(int)
    for r in D.runs:
        if r["phase"] == "main" and r["kind"] == "mutant":
            tot[(r["subject"], r["variant"])] += 1
            if r["status"] != "ok":
                crashed[(r["subject"], r["variant"])] += 1
    always = sorted(k for k, v in crashed.items() if v == tot[k])
    partial = sorted(k for k, v in crashed.items() if v < tot[k])
    eqc = sorted({(r["subject"], r["variant"]) for r in D.runs if r["kind"] in ("correct", "equivalent") and r["status"] != "ok"})
    L += ["", "## Crashes", "", f"- mutants that crashed on every run (excluded): {', '.join(f'{a} {b}' for a, b in always) or 'none'}",
          f"- mutants with some crashed runs: {', '.join(f'{a} {b} ({crashed[(a, b)]} runs)' for a, b in partial) or 'none'}",
          f"- correct kernels / equivalent mutants that crashed: {', '.join(f'{a} {b}' for a, b in eqc) or 'none'}", ""]


def sec_tolerance(D, L):
    if not D.tol_choice:
        return
    L += ["## Tuned-tolerance baselines", "",
          "One (atol, rtol) per kernel x dtype for all outputs of the op; torch = PyTorch reference in the kernel's dtype, "
          "exact = float64 value. tuned-post: for each rtol on a grid (16 per decade, 1e-9..10) the smallest atol with zero "
          "false alarms on all correct main runs, then the grid point that kills the most mutants (chosen jointly over the "
          "dtypes of an op): an upper bound for any fixed tolerance. tuned-diag: atol = rtol = smallest value with zero false "
          "alarms on all correct main runs. tuned-fair: atol = rtol tuned on the tune phase only (gauss data, first shape, "
          f"{D.meta['done']['tune']} extra seeds), evaluated on the main phase, which it never saw.", ""]
    L += ["| op | dtype | post/torch (atol, rtol) | post/exact (atol, rtol) | diag/torch | diag/exact | fair/torch | fair/exact |",
          "|---|---|---|---|---|---|---|---|"]
    tc = D.tol_choice
    for op in D.meta["ops"]:
        for dt in D.meta["dtypes"]:
            cells = []
            for ref in ("torch", "exact"):
                p = tc.get(ref, {}).get("post", {}).get((op, dt))
                cells.append(f"{p[0]:.3g}, {tc[ref]['grid'][p[1]]:.3g}" if p else "n/a")
            for rule in ("diag", "fair"):
                for ref in ("torch", "exact"):
                    v = tc.get(ref, {}).get(rule, {}).get((op, dt))
                    cells.append(_g(v))
            L.append(f"| {op} | {dt} | " + " | ".join(cells) + " |")
    L.append("")
    # fair baseline on the strict held-out subset (data kind and shape both differ from the tuning data)
    strict = [r for r in D.sel("main", "correct") if r["data"] != "gauss" and r["shape"] != D.tune_shape(r["subject"])]
    L += ["False alarms of tuned-fair on the strict held-out subset (correct runs whose data kind is not gauss and whose "
          "shape is not the tuning shape): " + "; ".join(f"{o} {fmt_rate(*D.rate(strict, o))}"
                                                         for o in ("tuned-fair/torch", "tuned-fair/exact") if o in D.flags), ""]


def sec_degen(D, L):
    if not D.sel("degen"):
        return
    L += ["## Degenerate rows (row mean square / variance ~ eps; " + ", ".join(D.meta["degen_ops"]) + ")", "",
          f"{D.meta['done']['degen']} seeds x {len(D.meta['dtypes'])} dtypes x {D.meta['n_shapes']} shapes per op; every row "
          "has mean square (rms_norm) or variance (layer_norm) eps x f, f log-uniform in [1/4, 4]. Tolerances of the tuned "
          "baselines are the ones chosen on the main phase.", ""]
    sec_false_alarms(D, L, "degen", "False alarms on degenerate rows")
    eff, inert, seen = D.effective("degen")
    K = {orc: D.kills("degen", orc) for orc in D.oracles}
    D.Kdeg = K
    L += ["Kills on degenerate rows (mutants of these ops with an observable effect on degenerate rows)", "",
          "| operator | n | " + " | ".join(D.oracles) + " |", "|---|---|" + "---|" * len(D.oracles)]
    for opr in FAULTS + ("all",):
        ms = [(op, n) for op, n, o in eff if opr == "all" or o == opr]
        if not ms:
            continue
        L.append(f"| {opr} | {len(ms)} | " + " | ".join(f"{sum(K[o].get(x, False) for x in ms)}/{len(ms)}"
                                                        for o in D.oracles) + " |")
    L.append("")


def sec_realbug(D, L):
    """Real bug (a buggy commit run as a variant of kind "realbug") and the probe phase (layouts where the "correct"
    kernel is known to be wrong)."""
    rb = [r for r in D.ok if r["kind"] == "realbug"]
    probe = D.sel("probe")
    if not rb and not probe:
        return
    orcs = D.oracles + [e for e in D.extra_names if e not in D.oracles]
    m = D.meta
    L += ["## Real bug: the pre-fix commit (vLLM PR #21783)", "",
          "Main phase: the pre-fix kernel runs on every main instance. It differs from the post-fix kernel only where the bug "
          "manifests (a sequence that starts inside a chunk with initial states and has more than BLOCK_SIZE_M rows in that "
          "chunk); detection = flagged on the pre-fix kernel while the post-fix kernel passes, over the instances where the "
          "outputs differ.", ""]
    man = [r for r in rb if r["phase"] == "main" and r.get("identical") == "0"]
    same = [r for r in rb if r["phase"] == "main" and r.get("identical") == "1"]
    if rb:
        groups = sorted({(r["subject"], r["dtype"]) for r in man})
        L += [f"- instances where the bug manifests: {len(man)}; bit-identical to the post-fix kernel: {len(same)}",
              "- manifesting instances per op x dtype x shape: " + (", ".join(
                  f"{op} {dt} {sh}: {sum(1 for r in man if (r['subject'], r['dtype'], r['shape']) == (op, dt, sh))}"
                  for op, dt, sh in sorted({(r["subject"], r["dtype"], r["shape"]) for r in man})) or "none"),
              f"- numoracle |o - v| / B on the pre-fix kernel (max over outputs), median / max over manifesting instances: "
              f"{_g(_med([_f(r['nm_ratio']) for r in man]))} / {_g(max([_f(r['nm_ratio']) for r in man], default=math.nan))}",
              "", "| oracle | detected (all) | " + " | ".join(f"{op} {dt}" for op, dt in groups) + " |",
              "|---|---|" + "---|" * len(groups)]
        for orc in orcs:
            def det(rs):
                k = n = 0
                for r in rs:
                    b = D.base(r)
                    if b is None:
                        continue
                    fb, fr = D.flag(orc, b["run_id"]), D.flag(orc, r["run_id"])
                    if fb is None or fr is None:
                        continue
                    n += 1
                    k += bool(fr and not fb)
                return k, n
            k, n = det(man)
            if n == 0:
                continue
            cells = []
            for op, dt in groups:
                kk, nn = det([r for r in man if (r["subject"], r["dtype"]) == (op, dt)])
                cells.append(f"{kk}/{nn}" if nn else "n/a")
            L.append(f"| {orc} | {fmt_rate(k, n)} | " + " | ".join(cells) + " |")
        L.append("")
        cor = D.sel("main", "correct")
        fa = [f"{e} {fmt_rate(*_rate_extra(D, cor, e))}" for e in D.extra_names]
        if fa:
            L += ["False alarms of the extra tolerance oracles on the post-fix kernel (main phase): " + "; ".join(fa), ""]
    if probe:
        pc = [r for r in probe if r["kind"] == "correct"]
        pb = [r for r in probe if r["kind"] == "realbug"]
        pk = [r for r in probe if r["kind"] == "control"]
        ctrl = {D.ikey(r): r for r in pk}
        L += ["## Probe: residual bug of the post-fix commit", "",
              "Layouts where a sequence that starts inside a chunk continues into the next chunk (" +
              "; ".join(f"{op}: {', '.join(v)}" for op, v in m.get("probe_shapes", {}).items()) + f"), "
              f"{m['done'].get('probe', 0)} seeds. The post-fix _state_passing_fwd_kernel resets the state to the "
              "sequence's initial state and then decays it with exp(dA_cs_last) of the whole chunk instead of from the "
              "sequence start, so every output of that sequence after that chunk is wrong (both references use the correct "
              "recurrence). Control = " + (m.get("probe_control") or "a correct kernel") + ": its flags are false "
              "alarms. Detected = flagged on the kernel while the control passes (same instance), as for kills.", "",
              "| oracle | control flagged (false alarm) | post-fix kernel detected (residual bug) | pre-fix kernel detected |",
              "|---|---|---|---|"]

        def pdet(rs, orc):
            k = n = 0
            for r in rs:
                c = ctrl.get(D.ikey(r))
                if c is None:
                    continue
                fr, fc = D.flag(orc, r["run_id"]), D.flag(orc, c["run_id"])
                if fr is None or fc is None:
                    continue
                n += 1
                k += bool(fr and not fc)
            return k, n
        for orc in orcs:
            a0, a1, a2 = _rate_any(D, pk, orc), pdet(pc, orc), pdet(pb, orc)
            if a0[1] == 0 and a1[1] == 0 and a2[1] == 0:
                continue
            L.append(f"| {orc} | {fmt_rate(*a0)} | {fmt_rate(*a1)} | {fmt_rate(*a2)} |")
        L += ["", "numoracle |o - v| / B (max over outputs), median / max: post-fix kernel "
                  f"{_g(_med([_f(r['nm_ratio']) for r in pc]))} / {_g(max([_f(r['nm_ratio']) for r in pc], default=math.nan))}; "
                  f"control {_g(_med([_f(r['nm_ratio']) for r in pk]))} / "
                  f"{_g(max([_f(r['nm_ratio']) for r in pk], default=math.nan))}", ""]
        for dt in m["dtypes"]:
            rs = [r for r in pc if r["dtype"] == dt]
            if rs:
                cells = []
                for orc in orcs:
                    k, n = pdet(rs, orc)
                    if n:
                        cells.append(f"{orc} {k}/{n}")
                L.append(f"- {dt}, post-fix kernel detected: " + ", ".join(cells))
        L.append("")


def _rate_extra(D, rs, orc):
    v = [D.flag(orc, r["run_id"]) for r in rs]
    v = [x for x in v if x is not None]
    return sum(v), len(v)


_rate_any = _rate_extra


def diag_rows(D, keys):
    """Per mutant: the output it moves most, and on the runs where it changed that output: |o - v|/B median and max,
    same-sign fraction of the magnitude bias, median Z; and the same numbers for the correct kernel on those instances."""
    rows = []
    for op, name in keys:
        mruns = [r for r in D.sel("main", "mutant", op) if r["variant"] == name]
        best = None
        outs = sorted({o for r in mruns for o in D.outputs[r["run_id"]]})
        for out in outs:
            ch = [r for r in mruns if D.outputs[r["run_id"]].get(out, {}).get("differs") == "1"]
            if not ch:
                continue
            med = _med([_f(D.outputs[r["run_id"]][out]["ratio"]) for r in ch])
            if best is None or med > best[0]:
                best = (med, out, ch)
        if best is None:
            rows.append(dict(op=op, name=name, out="-", n=0))
            continue
        _, out, ch = best

        def stats(rs):
            o = [D.outputs[r["run_id"]].get(out) for r in rs]
            o = [x for x in o if x]
            rat = [_f(x["ratio"]) for x in o]
            bias = [_f(x["bias"]) for x in o if not math.isnan(_f(x["bias"]))]
            pos = sum(b > 0 for b in bias) / len(bias) if bias else math.nan
            return dict(rmed=_med(rat), rmax=max(rat) if rat else math.nan,
                        same=max(pos, 1 - pos) if bias else math.nan, pos=pos, bias=_med(bias),
                        Z=_med([_f(x["Z"]) for x in o]), neff=_med([_f(x["neff"]) for x in o]),
                        stat=sum(x["stat"] == "fail" for x in o), n=len(o))
        mu = stats(ch)
        co = stats([D.base(r) for r in ch if D.base(r) is not None])
        rows.append(dict(op=op, name=name, out=out, n=mu["n"], mu=mu, co=co))
    return rows


def sec_diag(D, L):
    keys = [tuple(k.split(":")) for k in D.meta.get("diag_mutants", [])]
    if not keys and hasattr(D, "K"):
        keys = [(op, n) for op, n, _ in D.eff if not D.K["numoracle"].get((op, n))]
    if not keys:
        return
    rows = diag_rows(D, keys)
    L += ["## Missed-bug diagnostics (main phase)", "",
          "Output = the output the mutant moves most; over the runs where the mutant changed that output: |o - v|/B "
          "(B = certified bound; > 1 is flagged), same-sign = fraction of runs whose magnitude bias mean((o - v) sign(v) / B) "
          "has the majority sign (1 = always the same direction, 0.5 = random), Z = statistical-layer score (fails above "
          "tau ~ 1 + ..., only when the output has >= 64 independent units: neff), and the same numbers for the correct "
          "kernel on the same instances.", "",
          "| mutant | change | output | runs | ratio med / max (bug) | ratio med / max (correct) | same-sign bug / correct "
          "| share bias > 0 (bug) | bias med bug / correct | Z med bug / correct | neff | stat fails |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        desc = D.mdesc.get((r["op"], r["name"]), {}).get("desc", "")
        if r["n"] == 0:
            L.append(f"| {r['op']} {r['name']} | {desc} | - | 0 | inert | | | | | | | |")
            continue
        mu, co = r["mu"], r["co"]
        L.append(f"| {r['op']} {r['name']} | {desc} | {r['out']} | {r['n']} | {_g(mu['rmed'])} / {_g(mu['rmax'])} | "
                 f"{_g(co['rmed'])} / {_g(co['rmax'])} | {_g(mu['same'], '{:.2f}')} / {_g(co['same'], '{:.2f}')} | "
                 f"{_g(mu['pos'], '{:.2f}')} | {_g(mu['bias'])} / {_g(co['bias'])} | {_g(mu['Z'])} / {_g(co['Z'])} | "
                 f"{_g(mu['neff'], '{:.0f}')} | "
                 f"{mu['stat']}/{mu['n']} |")
    L.append("")
    if hasattr(D, "Kdeg"):
        deg = [(op, n) for op, n in keys if any(r["variant"] == n for r in D.sel("degen", "mutant", op))]
        if deg:
            L += ["Detection of these mutants on degenerate rows (instances flagged while the correct kernel passes / "
                  "instances):", "", "| mutant | " + " | ".join(D.oracles) + " |", "|---|" + "---|" * len(D.oracles)]
            for op, n in deg:
                cells = []
                for orc in D.oracles:
                    k = m = 0
                    for r in D.sel("degen", "mutant", op):
                        if r["variant"] != n:
                            continue
                        b = D.base(r)
                        if b is None:
                            continue
                        m += 1
                        k += bool(D.flags[orc].get(r["run_id"]) and D.flags[orc].get(b["run_id"]) is False)
                    cells.append(f"{k}/{m}")
                L.append(f"| {op} {n} | " + " | ".join(cells) + " |")
            L.append("")


def sec_audit(D, L):
    L += ["## Audit list: false alarms on correct kernels and equivalent mutants", "",
          "numoracle / numoracle-stat: every flagged element (merged over variants with the same element and values). "
          "Other oracles: one line per oracle x phase x op x dtype x output with the number of flagged runs and the worst "
          "element. All rows are in audit.csv.", ""]
    full = [a for a in D.audit if a.get("oracle") in ("numoracle", "numoracle-stat")]
    L += ["| oracle | phase | op | dtype | shape | data | seed | variants | output | index | kernel | torch ref | exact | "
          "numoracle B | score |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for a in full:
        k = tuple(a[x] for x in ("oracle", "phase", "subject", "dtype", "shape", "data", "seed", "output", "index",
                                  "kernel", "torch_ref", "exact", "bound", "score"))
        groups.setdefault(k, []).append(a["variant"])
    for k, vs in groups.items():
        who = ("correct + " if "correct" in vs else "") + f"{sum(v != 'correct' for v in vs)} equivalent"
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | {k[5]} | {k[6]} | {who} | {k[7]} | {k[8]} | "
                 f"{_g(_f(k[9]), '{:.6g}')} | {_g(_f(k[10]), '{:.6g}')} | {_g(_f(k[11]), '{:.6g}')} | {_g(_f(k[12]))} | "
                 f"{_g(_f(k[13]))} |")
    if not groups:
        L.append("| none | | | | | | | | | | | | | | |")
    L += ["", "| oracle | phase | op | dtype | output | flagged runs | worst: shape, data, seed, variant, index | kernel | "
          "torch ref | exact | excess |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    agg = {}
    for a in D.audit:
        if a.get("oracle") in ("numoracle", "numoracle-stat", None):
            continue
        k = (a["oracle"], a["phase"], a["subject"], a["dtype"], a["output"])
        g = agg.setdefault(k, dict(runs=set(), worst=None))
        g["runs"].add((a["shape"], a["data"], a["seed"], a["variant"]))
        if g["worst"] is None or _f(a["score"]) > _f(g["worst"]["score"]):
            g["worst"] = a
    for k, g in sorted(agg.items()):
        w = g["worst"]
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | {len(g['runs'])} | {w['shape']}, {w['data']}, "
                 f"{w['seed']}, {w['variant']}, {w['index']} | {_g(_f(w['kernel']), '{:.6g}')} | "
                 f"{_g(_f(w['torch_ref']), '{:.6g}')} | {_g(_f(w['exact']), '{:.6g}')} | {_g(_f(w['score']))} |")
    if not agg:
        L.append("| none | | | | | | | | | | |")
    tl = []
    for orc in TOL_ORACLES:
        if orc not in D.flags:
            continue
        for phase in ("main", "degen"):
            c = defaultdict(int)
            for r in D.sel(phase):
                if r["kind"] in ("correct", "equivalent") and D.flags[orc].get(r["run_id"]):
                    c[(r["subject"], r["dtype"], r["kind"])] += 1
            for (op, dt, kind), v in sorted(c.items()):
                tl.append(f"{orc} {phase} {op} {dt} {kind}: {v}")
    L += ["", "Tuned-tolerance false alarms (runs): " + ("; ".join(tl) if tl else "none"), ""]


def write_summary(out):
    D = Data(out)
    recompute_library(D)
    add_tolerance_oracles(D)
    L = []
    sec_header(D, L)
    sec_false_alarms(D, L)
    sec_fa_by_op(D, L)
    sec_kills(D, L)
    sec_tolerance(D, L)
    sec_degen(D, L)
    sec_realbug(D, L)
    sec_diag(D, L)
    sec_audit(D, L)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    from experiments.tolerance_frontier import write_frontier
    write_frontier(out)
    from experiments.tolerance_frontier import write_legacy_audit
    write_legacy_audit(D)
    from experiments.reduction_report import write_reduction_report
    write_reduction_report(out, D)
    return D


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/")
    a = ap.parse_args(argv)
    write_summary(a.out)
    print(f"[report] wrote {a.out}/summary.md")


if __name__ == "__main__":
    main()
