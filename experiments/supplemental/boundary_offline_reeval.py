"""Refresh retained GPU boundary outputs with the repaired oracle on CPU.

This is an offline reference/check evaluation, not a new hardware execution.
The original raw payloads and archive are read only. Every payload is verified
against its archive member and its inputs against boundary._inputs before use.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import importlib
import json
import math
from pathlib import Path
import platform
import zipfile

import torch

from experiments.supplemental.boundary import _inputs

ROOT = Path(__file__).resolve().parents[2]
SHADOW_SHA256 = "feb3bbf9ed45a43c4319403dfc2710f85c516f73a0cbfbabeb85c7d15b3078bd"
DELTA = 1e-6


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_bytes(value):
    return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def tensor_hash(value):
    """Digest dtype and shape as canonical JSON, followed by exact storage bytes."""
    header = json.dumps(dict(dtype=str(value.dtype), shape=list(value.shape)), sort_keys=True).encode()
    return hashlib.sha256(header + tensor_bytes(value)).hexdigest()


def source_hashes():
    paths = list((ROOT / "numoracle").rglob("*.py"))
    paths.extend((ROOT / "experiments/supplemental" / name for name in
                  ("boundary.py", "boundary_offline_reeval.py")))
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(paths)}


def safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe(v) for v in value]
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(safe(value), indent=2, allow_nan=False) + "\n")


def historical_feasibility(archives):
    results = []
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            members = [x for x in archive.infolist() if not x.is_dir()]
            raw = [x.filename for x in members if x.filename.endswith((".pt", ".pth", ".npy", ".npz", ".safetensors"))]
            with archive.open("historical_bugs/records.jsonl") as stream:
                records = [json.loads(line) for line in stream]
            with archive.open("historical_bugs/checks.jsonl") as stream:
                checks = [json.loads(line) for line in stream]
            output_schemas = sorted({tuple(sorted(v)) for row in records for v in row["outputs"].values()})
            results.append(dict(
                archive_path=str(path.resolve()), archive_sha256=sha256_file(path),
                member_count=len(archive.infolist()), file_count=len(members),
                tensor_members=raw, record_count=len(records), check_count=len(checks),
                output_names=sorted({key for row in records for key in row["outputs"]}),
                output_statistic_schemas=output_schemas,
                version_mode_counts={f"{v}/{m}": n for (v, m), n in
                                     Counter((r["version"], r["mode"]) for r in records).items()},
                input_sha256_count=len({r["input_sha256"] for r in records}),
                raw_gpu_outputs_available=False,
                faithful_complete_offline_reevaluation_possible=False,
                reason="records.outputs holds only statistics; checks retain limited indexed worst/failure witnesses, not complete GPU tensors. No raw tensor members are present.",
                limited_use="Audit archived claims or individual preserved scalar witnesses; cannot recompute complete revised bounds/verdicts/detection counts from missing outputs.",
            ))
    return dict(study="historical_liger1433", archives=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--out", default=str(ROOT / "results/post_audit_offline/boundary"))
    parser.add_argument("--historical-archive", action="append", default=[])
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    before = source_hashes()
    if before["numoracle/shadow.py"] != SHADOW_SHA256:
        raise ValueError("Unexpected shadow.py source; refusing to label this a repaired-oracle refresh")
    no = importlib.import_module("numoracle.shadow")
    ck = importlib.import_module("numoracle.check")
    out.mkdir(parents=True)
    (out / "checks").mkdir()
    write_json(out / "source_hashes_before.json", before)
    rows = []
    with zipfile.ZipFile(args.archive) as archive:
        archived_manifest = json.loads(archive.read("boundary/boundary_manifest.json"))
        expected = {c["case_id"] for c in archived_manifest["cases"]}
        paths = sorted(Path(args.raw).glob("case_*.pt"))
        if {p.stem for p in paths} != expected:
            raise ValueError("Extracted case set differs from the archived manifest")
        if archived_manifest["delta"] != DELTA or archived_manifest["fixed_inputs"] is not True:
            raise ValueError("Archived boundary configuration mismatch")
        for path in paths:
            member = "boundary/raw/" + path.name
            payload_sha = sha256_file(path)
            archive_sha = hashlib.sha256(archive.read(member)).hexdigest()
            if payload_sha != archive_sha:
                raise ValueError(f"Raw payload differs from original archive: {path}")
            saved = torch.load(path, map_location="cpu", weights_only=True)
            case = saved["case"]
            if saved["status"] != "checked" or saved["fixed_inputs"] is not True:
                raise ValueError(f"Incomplete or unexpected payload: {path}")
            mode = tuple(saved["acc_mode"])
            if mode != tuple(archived_manifest["acc_mode"]) or len(mode) != 2 or mode[0] != "rz":
                raise ValueError(f"Unexpected accumulator model: {mode}")
            inputs = saved["inputs"]
            regenerated = dict(zip(("A", "B"), _inputs(case)))
            input_hashes = {key: tensor_hash(value) for key, value in inputs.items()}
            if input_hashes != {key: tensor_hash(value) for key, value in regenerated.items()}:
                raise ValueError(f"Saved inputs differ from deterministic input contract: {path}")
            output = saved["output"]
            output_hash = tensor_hash(output)
            output_bytes_hash = hashlib.sha256(tensor_bytes(output)).hexdigest()
            # The construction, fixed-input context and public checker match the
            # original boundary.py. Only retained tensors are used; no GPU APIs.
            with no.options(fixed_inputs=True, acc_mode=mode):
                reference = no.matmul(no.shadow(inputs["A"]), no.shadow(inputs["B"]), acc="fp32", out=None)
                report = ck.check_max(output, reference, delta=DELTA, fixed_inputs=True)
                bound = ck.certified_bound(reference, delta=DELTA, fixed_inputs=True)
            exact = reference.v.detach().cpu()
            bound = bound.detach().cpu()
            error = (output.double() - exact).abs()
            ratio = torch.where(bound > 0, error / bound,
                                torch.where(error == 0, torch.zeros_like(error), torch.full_like(error, math.inf)))
            finite = torch.isfinite(bound) & torch.isfinite(exact)
            if reference.no_finite_bound:
                finite = torch.zeros_like(finite)
            old_bound = saved["bound_impl"]
            old_exact = saved["reference_value"]
            bounded = torch.isfinite(old_bound) & torch.isfinite(bound) & (old_bound > 0)
            comparison = bound[bounded] / old_bound[bounded]
            if output_hash != tensor_hash(output) or payload_sha != sha256_file(path):
                raise AssertionError(f"Original GPU output or raw payload was modified: {path}")
            details = report["details"]
            row = dict(case, archive_member=member, raw_payload_sha256=payload_sha,
                       archive_member_sha256=archive_sha, input_A_sha256=input_hashes["A"],
                       input_B_sha256=input_hashes["B"], input_contract_bitwise_match=True,
                       output_sha256=output_hash, output_storage_sha256=output_bytes_hash,
                       output_bytes_preserved=True, raw_payload_preserved=True,
                       acc_mode=list(mode), fixed_inputs=True, delta=DELTA,
                       old_verdict=saved["raw_report"]["verdict"], new_verdict=report["verdict"],
                       old_max_ratio=saved["raw_report"]["details"]["max_ratio"],
                       new_max_ratio=details["max_ratio"],
                       new_max_actual_error_over_bound=float(ratio[finite].max()) if bool(finite.any()) else None,
                       output_elements=int(details["output_numel"]),
                       certified_elements=int(details["output_numel"] - details["n_uncertified"]),
                       failed_elements=int(details["n_fail"]),
                       old_bound_sha256=tensor_hash(old_bound), new_bound_sha256=tensor_hash(bound),
                       old_bound_min=float(old_bound.min()), old_bound_max=float(old_bound.max()),
                       new_bound_min=float(bound.min()), new_bound_max=float(bound.max()),
                       new_over_old_bound_min=float(comparison.min()) if comparison.numel() else None,
                       new_over_old_bound_max=float(comparison.max()) if comparison.numel() else None,
                       bound_bitwise_unchanged=tensor_hash(old_bound) == tensor_hash(bound),
                       reference_bitwise_unchanged=tensor_hash(old_exact) == tensor_hash(exact),
                       max_absolute_reference_difference=float((old_exact - exact).abs().max()),
                       no_finite_bound=bool(reference.no_finite_bound))
            rows.append(row)
            write_json(out / "checks" / f"{case['case_id']}.json", dict(
                case=case, verification=row, old_check=saved["raw_report"], new_check=report,
                tensor_shape=list(output.shape), tensor_values_order="row-major flattened",
                old_bound=old_bound.flatten().tolist(), new_bound=bound.flatten().tolist(),
                old_reference=old_exact.flatten().tolist(), new_reference=exact.flatten().tolist(),
                new_deterministic_error=reference.D.detach().cpu().flatten().tolist(),
                actual_absolute_error=error.flatten().tolist(),
                new_certified_mask=finite.flatten().tolist(),
            ))
    after = source_hashes()
    write_json(out / "source_hashes_after.json", after)
    if before != after:
        raise RuntimeError("Source changed during boundary re-evaluation; results require review")
    write_json(out / "cases.json", rows)
    with (out / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(safe(v)) if isinstance(v, (dict, list)) else safe(v)
                         for k, v in row.items()} for row in rows)
    if args.historical_archive:
        write_json(out / "historical_1433_feasibility.json",
                   historical_feasibility([Path(p) for p in args.historical_archive]))
    count = sum(row["output_elements"] for row in rows)
    certified = sum(row["certified_elements"] for row in rows)
    summary = dict(
        status="complete", schema="boundary-offline-repaired-oracle/1",
        evaluation_backend="CPU", gpu_execution_performed=False,
        archive_path=str(Path(args.archive).resolve()), archive_sha256=sha256_file(args.archive),
        raw_input_directory=str(Path(args.raw).resolve()), source_sha256=before,
        source_hashes_unchanged=before == after, shadow_sha256=SHADOW_SHA256,
        python=platform.python_version(), torch=torch.__version__,
        hash_contract="tensor_sha256 = SHA256(json.dumps({dtype: str(dtype), shape: list(shape)}, sort_keys=True).encode() + contiguous raw uint8 bytes); output_storage_sha256 hashes raw bytes alone",
        reference='numoracle.shadow.matmul(shadow(A), shadow(B), acc="fp32", out=None)',
        checker="numoracle.check.check_max(delta=1e-6, fixed_inputs=True)",
        acc_mode=archived_manifest["acc_mode"], fixed_inputs=True, delta=DELTA,
        planned_cases=len(expected), completed_cases=len(rows),
        old_verdicts=dict(Counter(row["old_verdict"] for row in rows)),
        new_verdicts=dict(Counter(row["new_verdict"] for row in rows)),
        verdict_transitions=dict(Counter(f"{row['old_verdict']}->{row['new_verdict']}" for row in rows)),
        output_elements=count, certified_elements=certified,
        certification_coverage=certified / count if count else None,
        unchanged_bound_cases=sum(row["bound_bitwise_unchanged"] for row in rows),
        unchanged_reference_cases=sum(row["reference_bitwise_unchanged"] for row in rows),
        old_max_ratio=max(row["old_max_ratio"] for row in rows),
        new_max_ratio=max(row["new_max_ratio"] for row in rows),
        all_inputs_match_contract=all(row["input_contract_bitwise_match"] for row in rows),
        all_outputs_preserved=all(row["output_bytes_preserved"] for row in rows),
        all_payloads_match_archive=all(row["raw_payload_sha256"] == row["archive_member_sha256"] for row in rows),
        limitations=["Rechecks retained native GPU outputs; does not execute or validate a new GPU run.",
                     "Conditional on the archived calibrated accumulator model; does not prove hardware semantics or A1.",
                     "Fixed boundary inputs provide no probabilistic mean-zero evidence."],
    )
    write_json(out / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("status", "completed_cases", "old_verdicts", "new_verdicts",
          "verdict_transitions", "certified_elements", "output_elements", "old_max_ratio", "new_max_ratio",
          "unchanged_bound_cases", "unchanged_reference_cases", "source_hashes_unchanged")}, indent=2))


if __name__ == "__main__":
    main()
