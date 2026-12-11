"""Recheck archived GPU shift outputs on CPU using the repaired references.

No kernel or Torch tolerance reference is rerun. Input/output digests are checked
against both the saved tensor payloads and original per-run records. The three
certified modes are rebuilt with the original settings and paired on unchanged
GPU output bytes. Outputs go to a fresh directory, separate from the archive.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib
import json
from pathlib import Path
import platform
import time
from types import SimpleNamespace

import torch

from experiments import liger_subjects as liger
from experiments import unsloth_subjects as unsloth
from experiments.oracles import bits_equal
from experiments.supplemental import shift_detection as original
from experiments.t10.checks import SETTINGS, build_refs

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SHADOW = "feb3bbf9ed45a43c4319403dfc2710f85c516f73a0cbfbabeb85c7d15b3078bd"
MODES = {"full": "full", "bound_only": "A-noround", "fixed_input": "A-worst"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    paths = list((ROOT / "numoracle").rglob("*.py"))
    paths += [Path(__file__), Path(original.__file__), Path(liger.__file__), Path(unsloth.__file__),
              ROOT / "experiments/t10/checks.py", ROOT / "experiments/oracles.py"]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    require(not args.out.exists(), "Use a fresh output directory")
    source_before = sources()
    require(source_before["numoracle/shadow.py"] == EXPECTED_SHADOW, "Unexpected repaired shadow source")
    args.out.mkdir(parents=True)
    started = time.monotonic()
    meta = json.loads((args.raw_root / "meta.json").read_text())
    require(meta["status"] == "complete", "Archived campaign is incomplete")
    oldrows = [json.loads(line) for line in (args.raw_root / "rows.jsonl").read_text().splitlines()]
    old = {(r["case_id"], r["variant"], r["mode"]): r for r in oldrows}
    require(len(old) == len(oldrows), "Duplicate archived records")
    full_by_case = defaultdict(list)
    for row in oldrows:
        if row["mode"] == "full":
            full_by_case[row["case_id"]].append(row)
    settings = {mode: next(s for s in SETTINGS if s.name == name) for mode, name in MODES.items()}
    for mode, setting in settings.items():
        expected = dict(name=setting.name, flags=setting.flags, delta=setting.delta, rounded=setting.rounded)
        require(meta["t10_settings"][mode] == expected, "Archived setting differs: " + mode)
    adapters = {
        "liger": SimpleNamespace(numoracle_ref=liger.numoracle_ref),
        "unsloth": SimpleNamespace(numoracle_ref=lambda op, inputs: unsloth.REFS[op](inputs)),
    }
    inputs_manifest, rows = [], []
    manifest = dict(status="running", computation="CPU re-evaluation of retained native GPU outputs",
                    archive=str(args.archive.resolve()), archive_sha256=sha(args.archive),
                    original_repository_commit=meta.get("repository_commit"),
                    repaired_shadow_sha256=EXPECTED_SHADOW, source_sha256=source_before,
                    torch=torch.__version__, python=platform.python_version(),
                    kernel_executions=0, original_input_cases=len(meta["cases"]),
                    modes=list(MODES), original_meta_sha256=sha(args.raw_root / "meta.json"),
                    original_rows_sha256=sha(args.raw_root / "rows.jsonl"),
                    tolerance_baselines="Not recomputed: original GPU Torch reference tensors were not saved",
                    limitation="CPU float64 reference/check evaluation of unchanged GPU outputs; not a fresh GPU campaign")
    original._json(args.out / "manifest.json", manifest)
    try:
        with (args.out / "rows.jsonl").open("w") as stream:
            for index, case in enumerate(meta["cases"], 1):
                events = sorted(full_by_case[case["case_id"]], key=lambda r: (r["kind"] != "correct", r["variant"]))
                require(events and events[0]["variant"] == "correct", "Missing correct archived event")
                input_path = args.raw_root / events[0]["raw_input_path"]
                payload = torch.load(input_path, map_location="cpu", weights_only=False)
                require(payload["case"] == case, "Input case metadata mismatch")
                inputs, input_hash = original._raw_snapshot(payload["inputs"])
                require(input_hash == payload["input_sha256"] == events[0]["input_sha256"], "Input digest mismatch")
                inputs_manifest.append(dict(path=str(input_path.relative_to(args.raw_root)),
                                            file_sha256=sha(input_path), input_sha256=input_hash))
                built = build_refs(adapters[case["library"]], case["subject"], inputs, tuple(settings.values()))
                references = {mode: built[setting.name] for mode, setting in settings.items()}
                base_reports, correct_outputs = {}, None
                for event in events:
                    require(event["executed"] and event.get("raw_output_path"), "Archived event has no retained output")
                    output_path = args.raw_root / event["raw_output_path"]
                    output_payload = torch.load(output_path, map_location="cpu", weights_only=False)
                    require(output_payload["case"] == case and output_payload["variant"] == event["variant"], "Output metadata mismatch")
                    outputs, output_hash = original._raw_snapshot(output_payload["outputs"])
                    require(output_hash == output_payload["output_sha256"] == event["output_sha256"], "Output digest mismatch")
                    require(input_hash == output_payload["input_sha256"] == event["input_sha256"], "Output paired input mismatch")
                    require(output_payload["source_sha256"] == event["source_sha256"], "Kernel source fingerprint mismatch")
                    inputs_manifest.append(dict(path=str(output_path.relative_to(args.raw_root)), file_sha256=sha(output_path),
                                                input_sha256=input_hash, output_sha256=output_hash))
                    if event["kind"] == "correct":
                        correct_outputs = outputs
                        identical = None
                    else:
                        require(set(outputs) == set(correct_outputs), "Output names differ from control")
                        identical = all(bits_equal(outputs[k], correct_outputs[k]) for k in outputs)
                    require(identical is event["identical"], "Archived equality flag differs from retained tensor bytes")
                    common = {k: event[k] for k in ("case_id", "library", "subject", "shape", "dtype", "family", "seed", "config",
                              "variant", "kind", "mutation_operator", "source_sha256", "input_sha256", "output_sha256",
                              "raw_input_path", "raw_output_path", "adjustments")}
                    for mode, setting in settings.items():
                        prior = old[case["case_id"], event["variant"], mode]
                        require(prior["input_sha256"] == input_hash and prior["output_sha256"] == output_hash, "Mode digest mismatch")
                        result = original._certified(outputs, references[mode], references["full"], setting)
                        row = original._pair(dict(common, mode=mode, executed=True, identical=identical, **result), base_reports.get(mode))
                        row.update(original_status=prior["status"], original_verdict=prior["verdict"],
                                   original_detected=prior["detected"], original_max_error_over_bound=prior.get("max_error_over_bound"))
                        if event["kind"] == "correct":
                            base_reports[mode] = row
                        row = original._safe(row)
                        rows.append(row)
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    require(original._raw_snapshot(outputs)[1] == output_hash, "Checker modified retained outputs")
                stream.flush()
                if index % 12 == 0 or index == len(meta["cases"]):
                    print(f"shift inputs checked {index}/{len(meta['cases'])}", flush=True)
        require(sources() == source_before, "Source changed during re-evaluation")
        original._json(args.out / "summary.json", original.summarize(rows))
        original._json(args.out / "input_hashes.json", inputs_manifest)
        totals = {}
        for mode in MODES:
            chosen = [r for r in rows if r["mode"] == mode]
            controls = [r for r in chosen if r["kind"] == "correct"]
            mutants = [r for r in chosen if r["kind"] == "mutant"]
            totals[mode] = dict(correct_runs=len(controls), correct_false_alarms=sum(r["correct_false_alarm"] for r in controls),
                               correct_inconclusive=sum(r["verdict"] == "inconclusive" for r in controls),
                               mutant_runs=len(mutants), changed_output_runs=sum(r["identical"] is False for r in mutants),
                               paired_detections=sum(r["detected"] for r in mutants),
                               original_paired_detections=sum(r["original_detected"] for r in mutants),
                               changed_verdicts=sum(r["verdict"] != r["original_verdict"] for r in chosen),
                               verdict_transitions=dict(Counter(r["original_verdict"] + "->" + r["verdict"] for r in chosen)))
        original._json(args.out / "totals.json", totals)
        fields = [k for k in rows[0] if k not in ("details", "adjustments", "shape")]
        with (args.out / "rows.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        manifest.update(status="complete", input_cases=len(meta["cases"]), raw_files_verified=len(inputs_manifest),
                        checked_rows=len(rows), elapsed_seconds=time.monotonic()-started)
        original._json(args.out / "manifest.json", manifest)
        print(json.dumps(totals, indent=2), flush=True)
    except BaseException as exc:
        manifest.update(status="error", error=repr(exc), checked_rows=len(rows), elapsed_seconds=time.monotonic()-started)
        original._json(args.out / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    main()
