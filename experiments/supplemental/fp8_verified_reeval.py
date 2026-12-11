"""Verify archived FP8 tensors and record provenance around the existing CPU replay."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform

import torch

from experiments.supplemental import fp8_offline_reeval as replay

EXPECTED_SHADOW = "feb3bbf9ed45a43c4319403dfc2710f85c516f73a0cbfbabeb85c7d15b3078bd"
ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    paths = list((ROOT / "numoracle").rglob("*.py")) + [Path(__file__), Path(replay.__file__)]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--mechanisms", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    before = sources()
    if before["numoracle/shadow.py"] != EXPECTED_SHADOW:
        raise ValueError("Unexpected repaired shadow source")
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.mechanisms / "raw"
    verified = []
    for path in sorted(raw.glob("fp8_*.pt")):
        data = torch.load(path, map_location="cpu", weights_only=False)
        for group, key in (("inputs", "input_sha256"), ("outputs", "output_sha256"), ("auxiliary", "auxiliary_sha256")):
            actual = {k: replay.digest(v) for k, v in data[group].items()}
            if actual != data[key]:
                raise ValueError(f"Saved {group} digest mismatch: {path}")
        verified.append(dict(case_id=data["case"]["case_id"], path=str(path.relative_to(args.mechanisms)),
                             file_sha256=sha(path), input_sha256=data["input_sha256"],
                             output_sha256=data["output_sha256"], auxiliary_sha256=data["auxiliary_sha256"]))
    if len(verified) != 6:
        raise ValueError("Expected all six archived FP8 input cases")
    archived_manifest = json.loads((args.mechanisms / "mechanisms_manifest.json").read_text())
    if tuple(archived_manifest["fp8_calibrated_mode"]) != replay.ACC_MODE or archived_manifest["delta"] != replay.DELTA:
        raise ValueError("FP8 replay settings differ from saved campaign")
    output = args.out / "fp8_offline_reeval.csv"
    replay.main(["--raw", str(raw), "--out", str(output)])
    if sources() != before:
        raise ValueError("Source changed during FP8 replay")
    for record in verified:
        if sha(args.mechanisms / record["path"]) != record["file_sha256"]:
            raise ValueError("Retained tensors changed during replay")
    rows = list(csv.DictReader(output.open()))
    oldrows = [json.loads(line) for line in (args.mechanisms / "mechanisms_cases.jsonl").read_text().splitlines()]
    old = {(r["case_id"], r["variant"]): r for r in oldrows
           if r.get("family") == "existing_fp8_gemm" and r["setting"] == "full"}
    comparison, totals = [], {}
    for row in rows:
        if row["reference_mode"] == "accuracy" and row["variant"] != "paired_detection":
            prior = old[row["case_id"], row["variant"]]
            if row["output_sha256"] != prior["output_sha256"]:
                raise ValueError("Original run record output digest mismatch")
            comparison.append(dict(case_id=row["case_id"], variant=row["variant"],
                                   original_verdict=prior["verdict"], new_verdict=row["verdict"],
                                   output_sha256=row["output_sha256"]))
    for mode in ("accuracy", "parity"):
        chosen = [r for r in rows if r["reference_mode"] == mode]
        totals[mode] = dict(correct_verdicts=dict(Counter(r["verdict"] for r in chosen if r["variant"] == "correct")),
                            paired_detections=sum(r["verdict"] == "True" for r in chosen if r["variant"] == "paired_detection"),
                            input_cases=len(verified))
    result = dict(status="complete", computation="CPU reference/check re-evaluation of retained native GPU outputs",
                  archive=str(args.archive.resolve()), archive_sha256=sha(args.archive),
                  source_sha256=before, repaired_shadow_sha256=EXPECTED_SHADOW,
                  torch=torch.__version__, python=platform.python_version(), kernel_executions=0,
                  accumulator_mode=list(replay.ACC_MODE), delta=replay.DELTA,
                  verified_raw_files=verified, results_sha256=sha(output), totals=totals,
                  accuracy_comparison_with_original_gpu_check=comparison,
                  accuracy_changed_verdicts=sum(r["original_verdict"] != r["new_verdict"] for r in comparison),
                  parity_interpretation="Post-hoc quantized-input analysis; not part of original accuracy-mode campaign",
                  limitation=archived_manifest["fp8_opcode_contract"])
    (args.out / "manifest.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
