"""Small paired mutation study under the existing S1--S4 activation shifts.

Run from the repository root on a CUDA GPU::

    python -m experiments.supplemental.shift_detection --out results/shift_detection
    python -m experiments.supplemental.shift_detection --dry-run

The dry-run path uses only the standard library. Hardware/profile calibration is
the notebook preflight's responsibility; this module neither calibrates nor tunes
on shifted inputs. It changes no reference, numerical rule, or core check.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time
from types import SimpleNamespace


SUBJECTS = (("liger", "rms_norm"), ("liger", "swiglu"), ("unsloth", "rms_layernorm"))
SHAPES = ((64, 1024), (37, 1000))
DTYPES = ("bf16", "fp16")
FAMILIES = ("S1", "S2", "S3", "S4")
MUTATIONS = ("M2", "M4", "M7")
MODES = ("full", "bound_only", "fixed_input", "fixed_1e2_torch", "assert_close_torch")
SEED_START = 73000
DELTA = 1e-6
FIELDS = (
    "case_id", "library", "subject", "shape", "dtype", "family", "seed", "config",
    "variant", "kind", "mutation_operator", "source_sha256", "mode", "status", "verdict",
    "input_sha256", "output_sha256", "raw_input_path", "raw_output_path",
    "correct_status", "correct_verdict", "identical", "executed", "paired_scored", "detected",
    "nonidentical_paired_scored", "correct_false_alarm", "N", "M", "finite_elements",
    "finite_fraction", "bound_median", "bound_max", "bound_to_full_median", "max_error_over_bound",
    "output_nonfinite_elements", "delta", "radius_kind", "error", "adjustments", "details",
)


def plan(*, seeds=3, quick=False):
    """Return the complete, verdict-independent input grid without GPU imports."""
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError("seeds must be a positive integer")
    seed_count = 1 if quick else seeds
    shapes, dtypes = (SHAPES[:1], DTYPES[:1]) if quick else (SHAPES, DTYPES)
    cases = []
    for library, op in SUBJECTS:
        for shape in shapes:
            for dtype in dtypes:
                for family in FAMILIES:
                    for seed in range(SEED_START, SEED_START + seed_count):
                        label = "x".join(map(str, shape))
                        cases.append(dict(case_id=f"{library}/{op}/{label}/{dtype}/{family}/{seed}",
                                          library=library, subject=op, shape=list(shape), dtype=dtype,
                                          family=family, seed=seed, config="default"))
    return dict(schema="supplemental-shift-detection/1", quick=bool(quick), requested_seeds=seeds,
                seeds=list(range(SEED_START, SEED_START + seed_count)), dtypes=list(dtypes),
                families=list(FAMILIES), shapes=[list(s) for s in shapes], modes=list(MODES),
                delta=DELTA, cases=cases, input_cases=len(cases),
                selection="First generated source site per M2/M4/M7 (cap=1), before all outputs; no replacement",
                mutation_ids_requested=[f"{m}#0" for m in MUTATIONS],
                maximum_kernel_executions=len(cases) * (1 + len(MUTATIONS)),
                calibration="No calibration or fitting in this runner; use independent notebook hardware preflight",
                scope="Paired descriptive case study; seeds/runs are not independent defect samples")


def _safe(value):
    """Strict JSON, retaining nonfinite diagnostic values explicitly as strings."""
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value


def _json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_safe(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _pair(row, correct):
    """Pair on the same input/mode; a crash or inconclusive result cannot kill."""
    row["correct_status"] = correct.get("status") if correct else None
    row["correct_verdict"] = correct.get("verdict") if correct else None
    scored = bool(row.get("executed") and row.get("verdict") in ("pass", "fail")
                  and correct and correct.get("executed") and correct.get("verdict") == "pass")
    mutant = row["kind"] == "mutant"
    row["paired_scored"] = mutant and scored
    row["detected"] = bool(mutant and scored and row.get("identical") is False and row["verdict"] == "fail")
    row["nonidentical_paired_scored"] = bool(mutant and scored and row.get("identical") is False)
    row["correct_false_alarm"] = row["kind"] == "correct" and row.get("verdict") == "fail"
    return row


def summarize(rows):
    """Keep denominators separate; no survivor-only or pooled significance claim."""
    result = []
    groups = sorted({(r["library"], r["subject"], r["family"], r["mode"]) for r in rows})
    for key in groups:
        group = [r for r in rows if tuple(r[k] for k in ("library", "subject", "family", "mode")) == key]
        correct = [r for r in group if r["kind"] == "correct"]
        mutants = [r for r in group if r["kind"] == "mutant"]
        result.append(dict(zip(("library", "subject", "family", "mode"), key),
            correct_attempted=len(correct),
            correct_scored=sum(r.get("verdict") in ("pass", "fail") for r in correct),
            correct_false_alarms=sum(bool(r.get("correct_false_alarm")) for r in correct),
            correct_inconclusive=sum(r.get("verdict") == "inconclusive" for r in correct),
            mutant_attempted=len(mutants), mutant_executed=sum(bool(r.get("executed")) for r in mutants),
            mutant_crashes=sum(r["status"] == "kernel_crash" for r in mutants),
            mutant_inconclusive=sum(r.get("verdict") == "inconclusive" for r in mutants),
            identical_runs=sum(r.get("identical") is True for r in mutants),
            nonidentical_runs=sum(r.get("identical") is False for r in mutants),
            paired_scored=sum(bool(r.get("paired_scored")) for r in mutants),
            paired_detections=sum(bool(r.get("detected")) for r in mutants),
            nonidentical_paired_scored=sum(bool(r.get("nonidentical_paired_scored")) for r in mutants),
            nonidentical_detections=sum(bool(r.get("detected")) and r.get("identical") is False for r in mutants)))
    return result


def _certified(outputs, refs, full_refs, setting):
    """Compose unchanged public checks while preserving their inconclusive state."""
    import importlib
    import torch
    ck = importlib.import_module("numoracle.check")
    from experiments.t10.checks import context
    from numoracle.shadow import p_not_G
    N, M = sum(s.numel() for s in refs.values()), sum(s.m_int for s in refs.values())
    with context(setting):
        if p_not_G(M) > setting.delta / 2:
            return dict(status="unsupported_at_delta", verdict="inconclusive", N=N, M=M,
                        finite_elements=0, finite_fraction=0.0, delta=setting.delta,
                        radius_kind="certified_bound", details={"reason": "whole-call intermediate budget"})
        details, all_bounds, relative_bounds, ratios = {}, [], [], []
        finite_count, nonfinite_outputs, verdicts = 0, 0, []
        for name, s in refs.items():
            output = outputs[name].double()
            B = ck.certified_bound(s, delta=setting.delta, N=N)
            certified = torch.isfinite(s.v) & torch.isfinite(B)
            if s.no_finite_bound:
                certified = torch.zeros_like(certified)
            reports = [ck.check_max(output, s, delta=setting.delta, _N=N)]
            if setting.rounded and s.pre is not None and s.fmt is not None:
                reports.append(ck.check_rounded(output, s, delta=setting.delta, _N=N))
                Bpre = ck.certified_bound(s.pre, delta=setting.delta, N=N)
                certified &= torch.isfinite(s.pre.v) & torch.isfinite(Bpre)
            verdicts.extend(r["verdict"] for r in reports)
            finite_count += int(certified.sum())
            nonfinite_outputs += int((~torch.isfinite(output)).sum())
            if bool(certified.any()):
                all_bounds.append(B[certified])
                error = (output - s.v).abs()
                ratio = torch.where(B > 0, error / B.clamp_min(1e-300),
                                    torch.where(error == 0, 0., math.inf))
                ratios.append(torch.nan_to_num(ratio[certified], nan=math.inf, posinf=math.inf))
            # Full-reference bounds require their own construction/check context.
            from experiments.t10.checks import SETTINGS
            with context(next(s for s in SETTINGS if s.name == "full")):
                Bfull = ck.certified_bound(full_refs[name], delta=setting.delta, N=N)
            both = certified & torch.isfinite(Bfull) & (Bfull > 0)
            if bool(both.any()):
                relative_bounds.append(B[both] / Bfull[both])
            details[name] = dict(checks=reports, finite_elements=int(certified.sum()), elements=s.numel())
        verdict = "fail" if "fail" in verdicts else "inconclusive" if "inconclusive" in verdicts else "pass"
        bound_values = torch.cat(all_bounds) if all_bounds else None
        return dict(status="ok" if finite_count == N else "partial_certification", verdict=verdict,
                    N=N, M=M, finite_elements=finite_count, finite_fraction=finite_count/N if N else 0.,
                    bound_median=float(bound_values.median()) if bound_values is not None else None,
                    bound_max=float(bound_values.max()) if bound_values is not None else None,
                    bound_to_full_median=float(torch.cat(relative_bounds).median()) if relative_bounds else None,
                    max_error_over_bound=float(torch.cat(ratios).max()) if ratios else None,
                    output_nonfinite_elements=nonfinite_outputs, delta=setting.delta,
                    radius_kind="certified_bound", details=details)


def _baseline(outputs, tref, dtype, mode):
    import torch
    from experiments.oracles import AC_DEFAULT, _close
    atol, rtol = (1e-2, 1e-2) if mode == "fixed_1e2_torch" else AC_DEFAULT[dtype]
    N = sum(o.numel() for o in outputs.values())
    # The legacy helper treats some nonfinite reference pairs specially. Do not
    # silently turn those into a scored tolerance comparison under these shifts.
    if any(not bool(torch.isfinite(tref[k]).all()) for k in outputs):
        return dict(status="nonfinite_reference", verdict="inconclusive", N=N,
                    radius_kind="tolerance_radius", details={"atol": atol, "rtol": rtol})
    details, radii = {}, []
    for name, output in outputs.items():
        passed, index, excess = _close(output, tref[name], atol, rtol)
        details[name] = dict(pass_check=passed, worst_flat_index=index, excess=excess)
        radii.append((atol + rtol * tref[name].double().abs()).flatten())
    radius = torch.cat(radii)
    return dict(status="ok", verdict="pass" if all(d["pass_check"] for d in details.values()) else "fail",
                N=N, bound_median=float(radius.median()), bound_max=float(radius.max()),
                output_nonfinite_elements=sum(int((~torch.isfinite(o)).sum()) for o in outputs.values()),
                radius_kind="tolerance_radius", details=dict(atol=atol, rtol=rtol, outputs=details))


def _resolve_sources(declared):
    """Resolve pinned adapters and deterministic sites, without running a kernel."""
    from experiments.liger_subjects import Liger
    from experiments.unsloth_subjects import Unsloth
    from experiments.unsloth_loader import DEFAULT_ROOT, read_source as unsloth_source
    repository = Path(__file__).resolve().parents[2]
    args = SimpleNamespace(liger_dir=str(repository / "third_party/Liger-Kernel"),
                           unsloth_dir=str(repository / DEFAULT_ROOT), ce_reductions="mean,none")
    subjects = {"liger": Liger(args), "unsloth": Unsloth(args)}
    selected, descriptors, commits = {}, {}, {}
    for library, op in SUBJECTS:
        subject = subjects[library]
        if any(tuple(s) not in [tuple(x) for x in subject.shapes[op]] for s in declared["shapes"]):
            raise ValueError(f"Declared shapes no longer match the pinned adapter: {library}/{op}")
        source = (subject.LL.read_source(subject.src, op) if library == "liger"
                  else unsloth_source(subject.root, op))
        original_hash = hashlib.sha256(source.encode()).hexdigest()
        generated = subject.mutants(op, cap=1)
        variants = [m for m in generated if m.kind == "mutant" and m.operator in MUTATIONS]
        selected[(library, op)] = variants
        descriptions = []
        for mutant in variants:
            descriptions.append(dict(id=mutant.name, operator=mutant.operator, kernel=mutant.kernel,
                line=mutant.line, description=mutant.desc,
                source_sha256=hashlib.sha256(mutant.source.encode()).hexdigest(),
                original_source_sha256=original_hash,
                source_file=f"mutant_sources/{library}_{op}_{mutant.name.replace('#', '_')}.py"))
        descriptors[f"{library}/{op}"] = dict(selected=descriptions, original_source_sha256=original_hash,
            absent_operators=[m for m in MUTATIONS if not any(v.operator == m for v in variants)],
            selection_before_outputs=True, profile=subject.profiles, config=subject.config)
        commits.update(subject.commits())
    return subjects, selected, descriptors, commits


def _raw_snapshot(values):
    """CPU snapshot and stable content hash, including dtype, shape, and bf16 bytes."""
    import torch
    snapshot = {k: v.detach().cpu().contiguous().clone() if torch.is_tensor(v) else v
                for k, v in values.items()}
    digest = hashlib.sha256()
    for name in sorted(snapshot):
        value = snapshot[name]
        descriptor = dict(name=name)
        if torch.is_tensor(value):
            descriptor.update(dtype=str(value.dtype), shape=list(value.shape), kind="tensor")
            # Hash uint8 storage rather than converting low precision values to NumPy floats.
            payload = value.reshape(-1).view(torch.uint8).numpy().tobytes()
        else:
            descriptor.update(kind="value", value=_safe(value))
            payload = b""
        header = json.dumps(descriptor, sort_keys=True, allow_nan=False).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return snapshot, digest.hexdigest()


def prepare_plan(out_dir, *, device="cuda", seeds=3, quick=False):
    """Fetch pinned subject sources, save and print the manifest; run no kernels.

    Call this in the notebook cell before ``run``. Tensor libraries may be
    imported to resolve the existing adapters, but CUDA availability is not
    required and no tensor/GPU benchmark is executed. ``--dry-run`` needs neither.
    """
    declared = plan(seeds=seeds, quick=quick)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any((root / name).exists() for name in ("meta.json", "rows.jsonl", "rows.csv")):
        raise FileExistsError(f"Use a fresh output directory; existing records in {root}")
    from experiments.provenance import source_provenance
    _, selected, descriptors, commits = _resolve_sources(declared)
    (root / "mutant_sources").mkdir()
    for (library, op), variants in selected.items():
        for mutant in variants:
            (root / "mutant_sources" / f"{library}_{op}_{mutant.name.replace('#', '_')}.py").write_text(mutant.source)
    repository = Path(__file__).resolve().parents[2]
    git = subprocess.run(["git", "-C", str(repository), "rev-parse", "HEAD"], capture_output=True, text=True)
    meta = dict(declared, status="prepared", prepared_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                completed_cases=0, source_commits=commits, mutants=descriptors,
                python=platform.python_version(), device_requested=device, stop_reason=None,
                repository_commit=git.stdout.strip() if git.returncode == 0 else None,
                provenance=source_provenance(),
                planned_kernel_executions=sum(1 + len(selected[(c["library"], c["subject"])]) for c in declared["cases"]))
    _json(root / "mutants.json", descriptors)
    _json(root / "meta.json", meta)
    print(json.dumps(dict(stage="shift_plan_saved", path=str(root / "meta.json"),
                          input_cases=declared["input_cases"], mutants=descriptors), indent=2), flush=True)
    return meta


def run(out_dir, *, device="cuda", seeds=3, quick=False, progress=None):
    """Run on real CUDA; return raw rows. ``progress`` receives event dictionaries.

    JSONL and CSV are flushed after every row. A correct-kernel certified failure
    saves a tensor witness and returns with ``meta.json.status`` set to
    ``stopped_correct_failure``. Mutant crashes are retained and never count as
    kills. A previously prepared manifest is reused after source-hash validation;
    an output directory with execution records is never overwritten.
    """
    declared = plan(seeds=seeds, quick=quick)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any((root / name).exists() for name in ("rows.jsonl", "rows.csv")):
        raise FileExistsError(f"Use a fresh output directory; existing execution records in {root}")
    meta = (json.loads((root / "meta.json").read_text()) if (root / "meta.json").exists()
            else prepare_plan(root, device=device, seeds=seeds, quick=quick))
    if meta.get("status") != "prepared" or any(meta.get(k) != v for k, v in declared.items()):
        raise ValueError("Prepared manifest must match the requested grid and have no prior execution")
    if meta.get("device_requested") != device:
        raise ValueError("Device differs from prepared manifest")
    start = time.monotonic()
    meta.update(status="starting", started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _json(root / "meta.json", meta)
    rows = []

    def emit(event):
        if progress:
            progress(event)

    try:
        if not str(device).startswith("cuda") or os.environ.get("TRITON_INTERPRET") == "1":
            raise ValueError("This study requires real CUDA; use --dry-run for a CPU-only plan")
        import torch
        import triton
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; no GPU results were produced")
        from experiments.oracles import bits_equal
        from experiments.provenance import source_provenance
        from experiments.t10.checks import SETTINGS, build_refs, context
        from experiments.t10.stress import shifted_inputs
        repository = Path(__file__).resolve().parents[2]
        git = subprocess.run(["git", "-C", str(repository), "rev-parse", "HEAD"], capture_output=True, text=True)
        provenance = source_provenance()
        if provenance["source_sha256"] != meta["provenance"]["source_sha256"]:
            raise ValueError("Repository source hashes changed after plan preparation; use a fresh plan")
        if (git.stdout.strip() if git.returncode == 0 else None) != meta["repository_commit"]:
            raise ValueError("Repository commit changed after plan preparation")
        meta.update(gpu=torch.cuda.get_device_name(device), capability=list(torch.cuda.get_device_capability(device)),
                    torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__,
                    provenance=provenance)
        subjects, selected, descriptors, commits = _resolve_sources(declared)
        if descriptors != meta["mutants"] or commits != meta["source_commits"]:
            raise ValueError("Pinned subject/mutant hashes differ from the prepared manifest")
        for description in descriptors.values():
            for mutant in description["selected"]:
                if hashlib.sha256((root / mutant["source_file"]).read_bytes()).hexdigest() != mutant["source_sha256"]:
                    raise ValueError("Saved mutant source differs from the prepared manifest")
        meta["status"] = "running"
        meta["raw_data"] = dict(policy="All completed case inputs and every successful variant output retained",
                                hash="SHA256 over named values; tensor dtype + shape + contiguous uint8 bytes")
        _json(root / "meta.json", meta)
        raw_dir = root / "raw"
        raw_dir.mkdir()
        settings = {alias: next(s for s in SETTINGS if s.name == name) for alias, name in
                    (("full", "full"), ("bound_only", "A-noround"), ("fixed_input", "A-worst"))}
        if any(s.delta != DELTA for s in settings.values()):
            raise ValueError("Existing T10 settings no longer match the declared delta")
        meta["t10_settings"] = {k: dict(name=s.name, flags=s.flags, delta=s.delta, rounded=s.rounded)
                                for k, s in settings.items()}
        _json(root / "meta.json", meta)
        emit(dict(stage="shift_detection", event="plan_verified", manifest=str(root / "meta.json")))
        modules = {}
        with (root / "rows.jsonl").open("w") as journal, (root / "rows.csv").open("w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=FIELDS)
            writer.writeheader()

            def append(row):
                row = _safe(row)
                rows.append(row)
                journal.write(json.dumps(row, allow_nan=False) + "\n")
                journal.flush()
                writer.writerow({k: json.dumps(row.get(k), allow_nan=False) if isinstance(row.get(k), (dict, list))
                                 else row.get(k) for k in FIELDS})
                csvfile.flush()

            stopped = False
            for case_index, case in enumerate(declared["cases"], 1):
                library, op = case["library"], case["subject"]
                subject = subjects[library]
                variants = [None] + selected[(library, op)]
                adjustments = {}
                input_hash, input_path = None, None
                base_reports, correct_outputs = {}, None
                try:
                    with context(settings["full"]):
                        inputs, _, adjustments = shifted_inputs(subject, op, tuple(case["shape"]),
                            case["dtype"], case["seed"], case["family"], device, case["config"])
                    input_snapshot, input_hash = _raw_snapshot(inputs)
                    input_path = f"raw/case_{case_index:04d}_inputs.pt"
                    torch.save(dict(case=case, inputs=input_snapshot, input_sha256=input_hash,
                                    adjustments=adjustments), root / input_path)
                    built = build_refs(subject, op, inputs, settings=tuple(settings.values()))
                    references = {alias: built[setting.name] for alias, setting in settings.items()}
                    full_refs = references["full"]
                    tref = subject.torch_ref(op, inputs)
                except Exception as exc:
                    for mutant in variants:
                        for mode in MODES:
                            row = dict(case, variant="correct" if mutant is None else mutant.name,
                                       kind="correct" if mutant is None else "mutant", mode=mode,
                                       mutation_operator=None if mutant is None else mutant.operator,
                                       status="reference_error", verdict="inconclusive", executed=False,
                                       input_sha256=input_hash, raw_input_path=input_path,
                                       identical=None, error=f"{type(exc).__name__}: {exc}", adjustments=adjustments)
                            append(_pair(row, None))
                    meta["status"], meta["stop_reason"] = "stopped_reference_error", str(exc)
                    break
                for mutant in variants:
                    variant = "correct" if mutant is None else mutant.name
                    common = dict(case, variant=variant, kind="correct" if mutant is None else "mutant",
                                  mutation_operator=None if mutant is None else mutant.operator,
                                  source_sha256=(meta["mutants"][f"{library}/{op}"]["original_source_sha256"]
                                      if mutant is None else hashlib.sha256(mutant.source.encode()).hexdigest()),
                                  input_sha256=input_hash, raw_input_path=input_path,
                                  adjustments=adjustments)
                    execution_stage = "kernel"
                    try:
                        key = (library, op, variant)
                        if key not in modules:
                            modules[key] = subject.load(op, mutant)
                        # Each invocation gets fresh tensors cloned from the one shifted input.
                        prepared = {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in inputs.items()}
                        outputs = {k: v.detach().clone() for k, v in subject.run_kernel(modules[key], op, prepared).items()}
                        torch.cuda.synchronize(device)
                        execution_stage = "raw_output"
                        output_snapshot, output_hash = _raw_snapshot(outputs)
                        output_path = f"raw/case_{case_index:04d}_{variant.replace('#', '_')}.pt"
                        torch.save(dict(case=case, variant=variant, outputs=output_snapshot,
                                        output_sha256=output_hash, input_sha256=input_hash,
                                        source_sha256=common["source_sha256"]), root / output_path)
                        common.update(output_sha256=output_hash, raw_output_path=output_path)
                        if mutant is None:
                            correct_outputs = outputs
                        identical = None if mutant is None else all(bits_equal(outputs[k], correct_outputs[k]) for k in correct_outputs)
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        for mode in MODES:
                            append(_pair(dict(common, mode=mode,
                                              status="kernel_crash" if execution_stage == "kernel" else "raw_output_error",
                                              verdict="inconclusive", executed=execution_stage != "kernel",
                                              identical=None, error=error), base_reports.get(mode)))
                        if execution_stage != "kernel" or mutant is None or any(s in error.lower() for s in ("illegal memory access", "device-side assert", "context is destroyed")):
                            meta["status"] = "stopped_kernel_crash" if execution_stage == "kernel" else "stopped_raw_output_error"
                            meta["stop_reason"] = error
                            stopped = True
                            break
                        continue
                    failures = []
                    for mode in MODES:
                        try:
                            if mode in references:
                                result = _certified(outputs, references[mode], full_refs, settings[mode])
                            else:
                                result = _baseline(outputs, tref, case["dtype"], mode)
                        except Exception as exc:
                            result = dict(status="check_error", verdict="inconclusive", error=f"{type(exc).__name__}: {exc}")
                        row = _pair(dict(common, mode=mode, executed=True, identical=identical, **result), base_reports.get(mode))
                        if mutant is None:
                            base_reports[mode] = row
                            if mode in references and row["verdict"] == "fail":
                                failures.append(row)
                        append(row)
                    if failures:
                        witness = dict(case=case, rows=_safe(failures),
                            inputs={k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in inputs.items()},
                            outputs={k: v.detach().cpu() for k, v in outputs.items()})
                        torch.save(witness, root / "correct_failure_witness.pt")
                        _json(root / "correct_failure_witness.json", dict(case=case, rows=failures))
                        meta["status"], meta["stop_reason"] = "stopped_correct_failure", "Certified check rejected a correct kernel; witness preserved"
                        stopped = True
                        break
                if stopped:
                    break
                meta["completed_cases"] += 1
                meta["elapsed_seconds"] = time.monotonic() - start
                _json(root / "meta.json", meta)
                emit(dict(stage="shift_detection", completed=meta["completed_cases"], total=len(declared["cases"]), case_id=case["case_id"]))
            if meta["status"] == "running":
                meta["status"] = "complete_with_check_errors" if any(r["status"] == "check_error" for r in rows) else "complete"
    except BaseException as exc:
        meta["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        meta["stop_reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        meta.update(elapsed_seconds=time.monotonic() - start, raw_rows=len(rows))
        _json(root / "summary.json", summarize(rows))
        _json(root / "meta.json", meta)
    emit(dict(stage="shift_detection", status=meta["status"], rows=len(rows), out_dir=str(root)))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/supplemental_shift_detection")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps(plan(seeds=args.seeds, quick=args.quick), indent=2))
    elif args.prepare_only:
        prepare_plan(args.out, device=args.device, seeds=args.seeds, quick=args.quick)
    else:
        run(args.out, device=args.device, seeds=args.seeds, quick=args.quick, progress=lambda event: print(json.dumps(event), flush=True))


if __name__ == "__main__":
    main()
