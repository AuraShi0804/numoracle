"""Numerical mutation testing of real Triton kernels (Task 2: 2a = Liger-Kernel, 2b = vLLM Mamba2 SSD).

    python -m experiments.mutation --subjects liger --device cuda --seeds 20 --out results/
    python -m experiments.mutation --subjects vllm_ssd --device cuda --seeds 20 --out results/
    python -m experiments.mutation --subjects liger --device cuda --quick --out results/      # <= 5 min smoke test
    python -m experiments.report --out results/          # rebuild summary.md from the saved data (no GPU needed)

Oracles: see experiments/oracles.py. Phases of a run:
  tune   10 extra gauss seeds on the first shape, correct kernel only (tuning data of the "fair" tolerance baseline)
  main   seeds outermost (a time budget cuts seeds, not subjects); data kind per seed: gauss, t3, outlier in turn; every
         op x dtype x shape instance runs the correct kernel, every mutant and every equivalent mutant
  degen  ops with an eps (Liger: rms_norm, layer_norm): rows whose mean square / variance is ~eps, all variants
  probe  subjects with probe shapes (vLLM SSD): layouts outside the main phase where the "correct" kernel is known to
         be wrong (here: the residual state-passing bug of the post-fix commit); correct kernel and real bug only.
         Runs right after tune, so that a time budget that cuts the main phase never drops it
A mutant counts as killed by an oracle if, on some instance, the oracle flags the mutant but passes the correct kernel.
Outputs (per subject; Liger in --out, vLLM SSD in --out/vllm_ssd): runs.csv, outputs.csv (per output of each run),
tolstats.npz (tuned-tolerance statistics), audit.csv, mutants.md, mutants.json, meta.json, summary.md.
"""
import argparse
import csv
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from experiments import report as REP                              # noqa: E402
from experiments.oracles import (ORACLES, RTOL_GRID, TOL_REFS, _close, bits_equal, evaluate, tol_stats,  # noqa: E402
                                 unravel)
from experiments.output_stats import OutputStatistics, aggregate, by_output  # noqa: E402
from experiments.counterexample import CampaignStop, save_witness  # noqa: E402
from numoracle.check import certified_bound                       # noqa: E402

TUNE_SEEDS = tuple(range(1000, 1010))
RUN_KEYS = ["run_id", "subject", "dtype", "shape", "seed", "data", "phase", "config", "variant", "kind", "operator", "kernel",
            "status", *ORACLES, "nm_ratio", "nm_Z", "nm_output", "base_flags", "identical", "extra"]
OUT_KEYS = ["run_id", "output", "ratio", "cert", "rounded", "Z", "stat", "neff", "bias", "n", "differs"]


def _git_sha(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return "?"


def _triton_version():
    try:
        import triton
        return triton.__version__
    except Exception:
        return "n/a"


def _extra_flag(outs, tref, atol, rtol, sel):
    """Extra tolerance oracle: flagged if some selected element of some selected output fails |o - r| <= atol + rtol |r|
    against the torch reference. sel = None (every element of every output) or {output: index}."""
    for k, o in outs.items():
        if sel is not None and k not in sel:
            continue
        r = tref[k].reshape(o.shape)
        if sel is not None and sel[k] is not None:
            o, r = o[sel[k]], r[sel[k]]
        if not _close(o, r, atol, rtol)[0]:
            return True
    return False


def make_subject(name, args):
    if name == "liger":
        from experiments.liger_subjects import Liger
        return Liger(args)
    if name == "vllm_ssd":
        from experiments.vllm_ssd_subjects import VllmSSD
        return VllmSSD(args)
    if name == "unsloth":
        from experiments.unsloth_subjects import Unsloth
        return Unsloth(args)
    raise ValueError(f"unknown subject {name}")


def run_subject(subj, args, out):
    t0 = time.time()
    from experiments.provenance import source_provenance
    provenance = source_provenance()
    device = args.device
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "runs.csv")):
        raise FileExistsError(f"{out}/runs.csv exists; choose a new output directory to preserve the earlier run")
    if os.environ.get("TRITON_INTERPRET") == "1":       # CPU runs: make the interpreter's bf16 behave like compiled Triton
        from experiments.vllm_loader import patch_interpreter_bf16
        patch_interpreter_bf16()
    lib_tol = subj.lib_tol()
    ops = [o for o in subj.ops if not args.ops or o in args.ops.split(",")]
    dtypes = args.dtypes.split(",")
    seeds = 2 if args.quick else args.seeds
    n_shapes = 1 if args.quick else 4
    degen_seeds = 1 if args.quick else args.degen_seeds
    probe_seeds = 1 if args.quick else args.probe_seeds
    tune_seeds = TUNE_SEEDS[:2] if args.quick else TUNE_SEEDS
    phases = args.phases.split(",")
    budget = (args.budget_min if args.budget_min else (4.5 if args.quick else 55)) * 60
    mutants = {op: subj.mutants(op, args.cap) for op in ops}
    if args.quick:
        mutants = {op: [m for m in ms if m.name.endswith("#0") or m.kind == "realbug" or
                        (op == "cross_entropy" and m.name in ("M2#0", "M2#1", "M4#0"))]
                   for op, ms in mutants.items()}
    if args.only_variants:
        keep = set(args.only_variants.split(","))
        mutants = {op: [m for m in ms if m.name in keep or f"{op}:{m.name}" in keep] for op, ms in mutants.items()}
    modules = {}

    def module(op, m):
        key = (op, None if m is None else m.name)
        if key not in modules:
            try:
                modules[key] = subj.load(op, m)
            except Exception as e:                                     # syntax/import errors of a mutant
                modules[key] = e
        return modules[key]

    rows, outrows, audit, tol_f, tol_c = [], [], [], [], []
    output_stats = OutputStatistics()
    tm = dict(refs=0.0, kernel=0.0, oracles=0.0, tol=0.0)
    done = {"tune": 0, "main": 0, "degen": 0, "probe": 0}
    label = (lambda op, shape: subj.shape_label(op, shape)) if hasattr(subj, "shape_label") else \
        (lambda op, shape: "x".join(map(str, shape)))
    n_var = sum(len(v) for v in mutants.values()) + len(ops)
    print(f"[mutation] {subj.name}: ops={ops} dtypes={dtypes} seeds={seeds} shapes/op={n_shapes} variants={n_var} "
          f"phases={phases} budget={budget / 60:.0f} min", flush=True)

    def instance(phase, seed, kind, op, dt, shape, variants):
        configs = subj.configurations(op) if hasattr(subj, "configurations") else ("default",)
        for config in configs:
            actual_shape = subj.configured_shape(op, shape, config) if hasattr(subj, "configured_shape") else shape
            configured_instance(phase, seed, kind, op, dt, actual_shape, variants, config)

    def configured_instance(phase, seed, kind, op, dt, shape, variants, config):
        t1 = time.time()
        inp = subj.make_inputs(op, shape, dt, seed, kind, device)
        if hasattr(subj, "configure_inputs"):
            subj.configure_inputs(op, inp, config)
        tref = subj.torch_ref(op, inp)
        nref = subj.numoracle_ref(op, inp)
        tm["refs"] += time.time() - t1
        K = subj.reduction_length(op, shape)
        lt = {dt: subj.lib_tol_for(op, dt, shape)} if hasattr(subj, "lib_tol_for") else lib_tol.get(op, {})
        if hasattr(subj, 'lib_tol_for_config'):
            lt = {dt: subj.lib_tol_for_config(op, dt, shape, config)}
        extras = subj.extra_oracles(op, dt, shape) if hasattr(subj, "extra_oracles") else []
        base_flags, base_outs = None, None
        nref_ctrl = None
        for m in variants:
            vname = "correct" if m is None else m.name
            vkind = "correct" if m is None else m.kind
            row = dict(run_id=len(rows), subject=op, dtype=dt, shape=label(op, shape), seed=seed, data=kind,
                       phase=phase, config=config, variant=vname, kind=vkind, operator="-" if m is None else m.operator,
                       kernel="-" if m is None else m.kernel, status="ok")
            mod = module(op, m)
            try:
                if isinstance(mod, Exception):
                    raise mod
                t1 = time.time()
                outs = (subj.run_control(mod, op, inp) if vkind == "control" and hasattr(subj, "run_control")
                        else subj.run_kernel(mod, op, inp))
                outs = {k: v.detach().clone() for k, v in outs.items()}
                if device == "cuda":
                    torch.cuda.synchronize()
                t2 = time.time()
                nr = nref
                if vkind == "control" and hasattr(subj, "numoracle_ref_control"):   # a control with its own dataflow
                    if nref_ctrl is None:
                        nref_ctrl = subj.numoracle_ref_control(op, inp)
                    nr = nref_ctrl
                flags, det = evaluate(dt, K, outs, tref, nr, lt)
                if extras:
                    row["extra"] = ";".join(f"{name}={int(_extra_flag(outs, tref, a, r, sel))}"
                                            for name, a, r, sel in extras)
                tm["kernel"] += t2 - t1
                tm["oracles"] += time.time() - t2
            except Exception as e:
                row["status"] = "crash: " + repr(e).splitlines()[0][:160]
                rows.append(row)
                tol_f.append(np.full((len(TOL_REFS), len(RTOL_GRID)), np.nan, dtype=np.float32))
                tol_c.append(np.full(len(TOL_REFS), np.nan))
                if m is None:
                    print(f"[mutation] CORRECT KERNEL FAILED {op} {dt} {shape}: {e}", flush=True)
                    traceback.print_exc()
                    raise CampaignStop(f"correct kernel crashed: {op} {dt} {shape} {config}")
                continue
            if m is None:
                base_flags, base_outs = flags, outs
            elif base_outs is not None:      # bit-identical to the correct kernel on this instance?
                row["identical"] = int(all(bits_equal(outs[k], base_outs[k]) for k in base_outs))
            for orc in ORACLES:
                row[orc] = "" if flags[orc] is None else int(flags[orc])
            worst = max(det.items(), key=lambda kv: kv[1]["_nm"]["ratio"])
            row.update(nm_ratio=f"{worst[1]['_nm']['ratio']:.4g}", nm_Z=f"{max(d['_nm']['Z'] for d in det.values()):.4g}",
                       nm_output=worst[0], base_flags="" if base_flags is None else
                       "".join("1" if base_flags[o] else "0" for o in ORACLES))
            rows.append(row)
            for name, d in det.items():
                nm = d["_nm"]
                outrows.append(dict(run_id=row["run_id"], output=name, ratio=f"{nm['ratio']:.5g}", cert=nm["cert"],
                                    rounded=nm["rounded"], Z=f"{nm['Z']:.5g}", stat=nm["stat"], neff=f"{nm['neff']:.4g}",
                                    bias=f"{nm['bias']:.5g}", n=nm["n"],
                                    differs="" if (m is None or base_outs is None) else
                                    int(not bits_equal(outs[name], base_outs[name]))))
            if args.no_tol:
                tol_f.append(np.full((len(TOL_REFS), len(RTOL_GRID)), np.nan, dtype=np.float32))
                tol_c.append(np.full(len(TOL_REFS), np.nan))
            else:
                t1 = time.time()
                per_output = by_output(outs, tref, nr, audit=vkind in ("correct", "equivalent"))
                f, c = aggregate(per_output)
                output_stats.append(row["run_id"], per_output)
                tol_f.append(f)
                tol_c.append(c)
                tm["tol"] += time.time() - t1
            if vkind in ("correct", "equivalent") and phase != "probe":
                for orc in ORACLES:
                    if flags[orc]:
                        for name, d in det.items():
                            if d[orc] is not None and not d[orc][0]:
                                idx = unravel(d[orc][1], tuple(outs[name].shape))
                                audit.append(dict(oracle=orc, phase=phase, config=config, subject=op, dtype=dt, shape=row["shape"],
                                                  data=kind, seed=seed, variant=vname, output=name, index=idx,
                                                  kernel=float(outs[name].double()[idx]),
                                                  torch_ref=float(d["_ref"].double()[idx]),
                                                  exact=float(nr[name].v[idx]),
                                                  bound=float(certified_bound(nr[name], delta=d['_nm']['delta'],
                                                                             N=d['_nm']['N_tot'])[idx]), score=d[orc][2]))
            if vkind in ("correct", "equivalent") and phase != "probe" and flags["numoracle"]:
                witness = save_witness(out, row, inp, outs, nr)
                raise CampaignStop(f"certified failure on {vkind}: {witness}.md; reviewer audit required")
        del inp, tref, nref, nref_ctrl

    def over():
        return time.time() - t0 > budget

    stopped = []
    pops = [o for o in ops if o in getattr(subj, "probe_shapes", {})]
    dops = [o for o in getattr(subj, "degen_ops", ()) if o in ops]
    stop_kind = ""
    def deadline(signum, frame):
        raise CampaignStop("time budget reached; partial campaign, not a complete paper run")
    old_handler = signal.signal(signal.SIGALRM, deadline)
    old_term = signal.signal(signal.SIGTERM, deadline)
    signal.setitimer(signal.ITIMER_REAL, max(.01, budget - (time.time() - t0)))
    try:
        if "tune" in phases:
            for op in ops:
                for dt in dtypes:
                    for s in tune_seeds:
                        instance("tune", s, "gauss", op, dt, subj.shapes[op][0], [None])
            done["tune"] = len(tune_seeds)
            print(f"[mutation] tune phase done, {time.time() - t0:.0f}s", flush=True)
        if "probe" in phases and pops:
            for seed in range(probe_seeds):
                kind = subj.kinds[seed % len(subj.kinds)]
                for op in pops:
                    rb = [m for m in mutants[op] if m.kind == "realbug"] + \
                        (subj.probe_variants(op) if hasattr(subj, "probe_variants") else [])
                    for dt in dtypes:
                        for shape in subj.probe_shapes[op]:
                            instance("probe", seed, kind, op, dt, shape, [None] + rb)
                done["probe"] = seed + 1
            print(f"[mutation] probe phase done ({done['probe']} seeds), {time.time() - t0:.0f}s", flush=True)
        if "main" in phases:
            for seed in range(seeds):
                kind = subj.kinds[seed % len(subj.kinds)]
                if over():
                    stopped.append(f"main stopped by the time budget after {seed} seeds")
                    break
                for op in ops:
                    for dt in dtypes:
                        for shape in subj.shapes[op][:n_shapes]:
                            instance("main", seed, kind, op, dt, shape, [None] + mutants[op])
                done["main"] = seed + 1
                print(f"[mutation] main seed {seed} done ({kind}), {time.time() - t0:.0f}s, {len(rows)} runs (time in refs "
                      f"{tm['refs']:.0f}s, kernels {tm['kernel']:.0f}s, oracles {tm['oracles']:.0f}s, tolerance stats "
                      f"{tm['tol']:.0f}s)", flush=True)
        if "degen" in phases and dops:
            for seed in range(degen_seeds):
                if over():
                    stopped.append(f"degen stopped by the time budget after {seed} seeds")
                    break
                for op in dops:
                    for dt in dtypes:
                        for shape in subj.shapes[op][:n_shapes]:
                            instance("degen", seed, "degen", op, dt, shape, [None] + mutants[op])
                done["degen"] = seed + 1
            print(f"[mutation] degen phase done ({done['degen']} seeds), {time.time() - t0:.0f}s", flush=True)
    except CampaignStop as error:
        stopped.append(str(error))
        stop_kind = "budget" if str(error).startswith("time budget") else "blocked"
        print(f"[mutation] STOP: {error}", flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        signal.signal(signal.SIGTERM, old_term)
    # A deadline can arrive after a verdict was recorded but before tolerance reduction finished.
    while len(tol_f) < len(rows):
        tol_f.append(np.full((len(TOL_REFS), len(RTOL_GRID)), np.nan))
        tol_c.append(np.full(len(TOL_REFS), np.nan))
    elapsed = time.time() - t0

    with open(os.path.join(out, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUN_KEYS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in RUN_KEYS})
    with open(os.path.join(out, "outputs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_KEYS)
        w.writeheader()
        for r in outrows:
            w.writerow({k: r.get(k, "") for k in OUT_KEYS})
    np.savez_compressed(os.path.join(out, "tolstats.npz"), f=np.stack(tol_f) if tol_f else np.zeros((0, 2, len(RTOL_GRID))),
                        c=np.stack(tol_c) if tol_c else np.zeros((0, 2)), grid=RTOL_GRID, refs=np.array(TOL_REFS))
    output_stats.save(os.path.join(out, "tolstats_outputs.npz"))
    with open(os.path.join(out, "audit.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0].keys()) if audit else ["oracle"])
        w.writeheader()
        for a in audit:
            w.writerow(a)
    allm = [m for ms in mutants.values() for m in ms]
    with open(os.path.join(out, "mutants.md"), "w") as f:
        f.write("# Mutants\n\n")
        for m in allm:
            f.write(f"- `{m.op}` **{m.name}** ({m.kind}) in `{m.kernel}`{(' (' + m.file + ')') if m.file else ''} "
                    f"line {m.line}: {m.desc}\n")
    with open(os.path.join(out, "mutants.json"), "w") as f:
        json.dump([dict(op=m.op, name=m.name, operator=m.operator, kind=m.kind, kernel=m.kernel, line=m.line,
                        desc=m.desc, file=m.file) for m in allm], f, indent=1)
    meta = dict(subject=subj.name, title=subj.title, commits=subj.commits(), **provenance,
                repo_commit=_git_sha(os.path.dirname(os.path.abspath(__file__))),
                device=torch.cuda.get_device_name() if (device == "cuda" and torch.cuda.is_available()) else device,
                interpreter=os.environ.get("TRITON_INTERPRET") == "1",
                torch=torch.__version__, triton=_triton_version(), python=platform.python_version(),
                ops=ops, dtypes=dtypes, n_shapes=n_shapes, shapes={op: subj.shapes[op][:n_shapes] for op in ops},
                shape_labels={op: [label(op, s) for s in subj.shapes[op][:n_shapes]] for op in ops},
                probe_shapes={op: [label(op, s) for s in subj.probe_shapes[op]] for op in pops},
                probe_seeds=probe_seeds,
                extra_oracles=sorted({e[0] for op in ops for dt in dtypes for s in subj.shapes[op][:n_shapes]
                                      for e in (subj.extra_oracles(op, dt, s) if hasattr(subj, "extra_oracles") else [])}),
                lib_tol_table=subj.lib_tol_table() if hasattr(subj, "lib_tol_table") else [],
                probe_control=(subj.probe_variants(pops[0])[0].desc if pops and hasattr(subj, "probe_variants") else ""),
                stop_kind=stop_kind, seeds=seeds, kinds=list(subj.kinds), tune_seeds=list(tune_seeds), degen_seeds=degen_seeds,
                degen_ops=dops, phases=phases, done=done, stopped=stopped, elapsed_min=elapsed / 60,
                config=subj.config, profiles=subj.profiles, notes=getattr(subj, "notes", []),
                configurations={op: list(subj.configurations(op)) if hasattr(subj, "configurations") else ["default"]
                                for op in ops},
                configured_shapes={op: {c: [list(subj.configured_shape(op, s, c)) if hasattr(subj, "configured_shape") else list(s)
                                           for s in subj.shapes[op][:n_shapes]]
                                        for c in (subj.configurations(op) if hasattr(subj, "configurations") else ("default",))}
                                   for op in ops},
                lib_tol={op: {dt: v if isinstance(v, dict) else list(v) for dt, v in d.items()} for op, d in lib_tol.items()},
                lib_tol_doc=subj.lib_tol_doc() if hasattr(subj, "lib_tol_doc") else {},
                diag_mutants=args.diag_mutants.split(",") if args.diag_mutants else [])
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    report_start = time.time()
    REP.write_summary(out)
    meta["report_elapsed_sec"] = time.time() - report_start
    meta["campaign_wall_sec"] = time.time() - t0
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[mutation] wrote {out}/summary.md, runs.csv ({len(rows)} rows), outputs.csv, tolstats.npz, audit.csv "
          f"({len(audit)} rows), mutants.md", flush=True)
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", default="liger", help="comma list of liger, vllm_ssd, unsloth")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--degen-seeds", type=int, default=10)
    ap.add_argument("--out", default="results/")
    ap.add_argument("--quick", action="store_true", help="2 seeds, 1 shape, first mutant of each operator")
    ap.add_argument("--budget-min", type=float, default=None, help="time budget in minutes per subject (default 55, quick 4.5)")
    ap.add_argument("--liger-dir", default=os.path.join("third_party", "Liger-Kernel"))
    ap.add_argument("--vllm-dir", default="third_party", help="vLLM checkouts go to <dir>/vllm_<sha8>")
    from experiments.unsloth_loader import DEFAULT_ROOT
    ap.add_argument("--unsloth-dir", default=DEFAULT_ROOT, help="pinned Unsloth source checkout")
    ap.add_argument("--probe-seeds", type=int, default=10)
    ap.add_argument("--ops", default=None, help="subset of ops (default: all)")
    ap.add_argument("--dtypes", default="bf16,fp16,fp32")
    ap.add_argument("--cap", type=int, default=3, help="max mutants per operator per op module")
    ap.add_argument("--phases", default="tune,main,degen,probe", help="run order is always tune, probe, main, degen")
    ap.add_argument("--only-variants", default="", help="comma list of mutant names (op:name or name); correct always runs")
    ap.add_argument("--diag-mutants", default="", help="comma list op:name for the missed-bug table (default: auto)")
    ap.add_argument("--no-tol", action="store_true", help="skip the tuned-tolerance statistics (CPU diagnostics)")
    ap.add_argument("--ce-reductions", default="mean,none", help="Liger cross_entropy configurations (default: both)")
    args = ap.parse_args(argv)
    for name in args.subjects.split(","):
        subj = make_subject(name, args)
        out = args.out if name == "liger" else os.path.join(args.out, name)
        meta = run_subject(subj, args, out)
        if meta.get("stop_kind") == "blocked":
            raise SystemExit(2)


if __name__ == "__main__":
    main()
