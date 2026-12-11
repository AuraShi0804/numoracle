"""Rebuild Table 8 run counts and paired delta changes from T10 CSV records.

This is a CPU-only, standard-library reader.  It never invokes a kernel, imports
the numerical library, changes verdicts, or uses archived baseline verdicts.

Three denominators are emitted, never inferred from a published percentage:
  all_effective_mutant_runs: every main-phase input/run of a mutant that changes
      an output on at least one current-run ``full`` record (including crashes);
  output_producing_effective_mutant_runs: those events excluding kernel crashes,
      but retaining unchanged outputs;
  changed_output_runs: only current-run ``full`` records with identical=False.
The latter excludes unchanged outputs on an otherwise effective mutant.  Both
populations are fixed across settings.  Missing rows following a kernel crash,
unsupported delta, and inconclusive bounds remain visible, not passes.

A paired detection requires status=ok/verdict=fail on the mutant AND
base_status=ok/base_verdict=pass on its correct control at that same setting.
Every count refers to a whole kernel call, not an output element or a defect.
Held-out is a filter on main, not an additional set of runs to sum into main.

Run from the artifact root:
  python -m experiments.t10.paper_metrics --output results/T10/paper_metrics.json
Use --runs to read explicit files and --subset heldout or degen if desired.
Use --data-root to read the pinned default CSVs from a separate checkout.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ARTIFACT_COMMIT = "6eacd3dd50f57bc3cd69a9d1d8665737aa05dd87"
DEFAULT_INPUTS = {
    "results/T10/gpu/t10-v2_ablation_liger_G4_87abf7208ce5_20261006T052309Z/runs.csv":
        "f0a4d3819a290aa0e5d3fcf8e81381cb954fda05",
    "results/T10/gpu/t10-v2_ablation_unsloth_G4_78e3fbe115b0_20261006T060626Z/runs.csv":
        "ca5461287cf1549f4b8d618b2d8f26e5dea33fbd",
    "results/T10/gpu/t10-v3_ablation_vllm_ssd_G4_4ab3fcda5b3b_20261006T233621Z/runs.csv":
        "d71a3059503fc9a16c3b0200b21d78a770ead830",
}
IDENTITY = ("library", "phase", "subject", "dtype", "shape", "seed", "data", "config", "variant")
REQUIRED = set(IDENTITY) | {"kind", "setting", "status", "verdict", "identical", "base_status", "base_verdict", "heldout"}
STATUSES = {"ok", "crash", "unscored", "no_finite_bound", "unsupported_at_delta"}
DEFAULT_SETTINGS = ("full", "A-noq", "A-noord", "A-worst", "A-noround", "A-naive",
                    "delta-1e-3", "delta-1e-9", "delta-1e-12")
POPULATIONS = ("all_effective_mutant_runs", "output_producing_effective_mutant_runs", "changed_output_runs")


def flag(value):
    if value in (True, "True", "true", "1"):
        return True
    if value in (False, "False", "false", "0"):
        return False
    if value is None or value in ("", "None", "null"):
        return None
    raise ValueError("Unrecognized Boolean flag: %r" % (value,))


def identity(row):
    return tuple(row[k] for k in IDENTITY)


def mutant(row):
    return row["subject"], row["variant"]


def eligible(row):
    return (row["status"] == "ok" and row["base_status"] == "ok"
            and row["base_verdict"] == "pass")


def detected(row):
    return eligible(row) and row["verdict"] == "fail"


def percentage(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else None


def provenance(path):
    digest = hashlib.sha256()
    blob = hashlib.sha1(("blob %d\0" % path.stat().st_size).encode())
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
            blob.update(block)
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": digest.hexdigest(), "git_blob_sha1": blob.hexdigest()}


def selected(row, subset):
    if subset == "heldout":
        return row["phase"] == "main" and flag(row["heldout"]) is True
    return row["phase"] == subset


def load_records(paths, subset):
    """Parse one row at a time; retain only the selected subset's small fields."""
    records, sources = defaultdict(dict), []
    for path in map(Path, paths):
        source = provenance(path)
        source["csv_rows"] = source["selected_rows"] = 0
        source["libraries"] = []
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = REQUIRED - set(reader.fieldnames or ())
            if missing:
                raise ValueError("%s: missing columns %s" % (path, sorted(missing)))
            for line, raw in enumerate(reader, 2):
                source["csv_rows"] += 1
                if not selected(raw, subset):
                    continue
                source["selected_rows"] += 1
                row = {key: raw[key] for key in REQUIRED}
                row["identical"] = flag(row["identical"])
                lib = row["library"]
                if lib not in source["libraries"]:
                    source["libraries"].append(lib)
                if row["kind"] not in {"correct", "equivalent", "mutant"}:
                    raise ValueError("%s:%s: unexpected kind" % (path, line))
                if row["status"] not in STATUSES:
                    raise ValueError("%s:%s: unexpected status %r" % (path, line, row["status"]))
                if row["status"] == "ok" and row["verdict"] not in {"pass", "fail"}:
                    raise ValueError("%s:%s: scored row has no binary verdict" % (path, line))
                if row["status"] == "no_finite_bound" and row["verdict"] != "inconclusive":
                    raise ValueError("%s:%s: no_finite_bound must have inconclusive verdict" % (path, line))
                if row["status"] in {"crash", "unsupported_at_delta", "unscored"} and row["verdict"]:
                    raise ValueError("%s:%s: unscored status has a verdict" % (path, line))
                if row["status"] == "crash" and (row["setting"] != "full" or row["identical"] is not None
                                                   or row["base_status"] or row["base_verdict"]):
                    raise ValueError("%s:%s: malformed crash record" % (path, line))
                key = identity(row), row["setting"]
                if key in records[lib]:
                    raise ValueError("Duplicate event/setting (do not mix v2 and v3): %r" % (key,))
                records[lib][key] = row
        sources.append(source)
    if not records:
        raise ValueError("No rows for subset %r" % subset)
    return records, sources


def count_population(ids, by_event, setting):
    statuses, exclusions = Counter(), Counter()
    pair_ids, eligible_ids, killed = set(), set(), set()
    raw_rejections = 0
    for event in ids:
        row = by_event[event].get(setting)
        if row is None:
            statuses["missing_after_kernel_crash"] += 1
            exclusions["missing_after_kernel_crash"] += 1
            continue
        statuses[row["status"]] += 1
        if row["status"] == "ok" and row["verdict"] == "fail":
            raw_rejections += 1
        if eligible(row):
            eligible_ids.add(event)
            if detected(row):
                pair_ids.add(event)
                killed.add(mutant(row))
        elif row["status"] != "ok":
            exclusions["mutant_" + row["status"]] += 1
        elif row["base_status"] != "ok":
            exclusions["control_" + (row["base_status"] or "missing")] += 1
        else:
            exclusions["control_did_not_pass"] += 1
    count = len(ids)
    summary = {
        "denominator": count, "paired_detections": len(pair_ids),
        "paired_detection_percent": percentage(len(pair_ids), count),
        "scorable_pairs": len(eligible_ids),
        "percent_among_scorable_pairs": percentage(len(pair_ids), len(eligible_ids)),
        "raw_rejections": raw_rejections,
        "raw_rejection_percent": percentage(raw_rejections, count),
        "scored_mutant_runs": statuses["ok"],
        "raw_rejection_percent_among_scored_mutants": percentage(raw_rejections, statuses["ok"]),
        "mutants_killed": len(killed),
        "status_counts": dict(sorted(statuses.items())),
        "pair_exclusions": dict(sorted(exclusions.items())),
    }
    return summary, pair_ids, eligible_ids, killed


def summarize_library(rows, expected_settings=DEFAULT_SETTINGS):
    by_event = defaultdict(dict)
    for (event, setting), row in rows.items():
        by_event[event][setting] = row
    settings = sorted({setting for _, setting in rows})
    if set(settings) != set(expected_settings):
        raise ValueError("Campaign settings differ: expected=%s found=%s"
                         % (sorted(expected_settings), settings))
    if "full" not in settings:
        raise ValueError("Missing full setting")
    for event, values in by_event.items():
        full = values.get("full")
        if full is None:
            raise ValueError("No current full record for event %r" % (event,))
        if full["kind"] != "correct" and full["status"] != "crash" and full["identical"] is None:
            raise ValueError("Output-producing mutant/variant has unknown identity: %r" % (event,))
        expected = {"full", "A-naive"} & set(settings) if full["kind"] == "equivalent" else set(settings)
        if full["status"] == "crash":
            expected = {"full"}
        if set(values) != expected:
            raise ValueError("Missing/unexpected setting rows for %r: expected=%s found=%s"
                             % (event, sorted(expected), sorted(values)))
        for setting, row in values.items():
            if row["kind"] != full["kind"] or row["identical"] != full["identical"]:
                raise ValueError("Kernel-output identity varies across settings: %r" % (event,))
            if row["status"] == "crash":
                continue
            correct_event = event[:-1] + ("correct",)
            control = by_event.get(correct_event, {}).get(setting)
            if control is None:
                raise ValueError("Missing correct control for %r/%s" % (event, setting))
            if (row["base_status"], row["base_verdict"]) != (control["status"], control["verdict"]):
                raise ValueError("Saved paired-control fields disagree with control: %r/%s" % (event, setting))
            if row["identical"] is True and detected(row):
                raise ValueError("Bit-identical output counted as paired detection: %r/%s" % (event, setting))
    full_mutants = {event: values["full"] for event, values in by_event.items()
                    if values["full"]["kind"] == "mutant"}
    universe = {mutant(row) for row in full_mutants.values() if row["identical"] is False}
    effective_ids = {event for event, row in full_mutants.items() if mutant(row) in universe}
    output_ids = {event for event in effective_ids if full_mutants[event]["status"] != "crash"}
    changed_ids = {event for event, row in full_mutants.items() if row["identical"] is False}
    populations = dict(zip(POPULATIONS, (effective_ids, output_ids, changed_ids)))
    result = {
        "effective_mutants": len(universe),
        "effective_mutant_ids": [list(key) for key in sorted(universe)],
        "all_mutant_events": len(full_mutants),
        "all_effective_mutant_runs": len(effective_ids),
        "output_producing_effective_mutant_runs": len(output_ids),
        "changed_output_runs": len(changed_ids),
        "unchanged_effective_mutant_runs": sum(full_mutants[e]["identical"] is True for e in effective_ids),
        "unknown_output_effective_mutant_runs": sum(full_mutants[e]["identical"] is None for e in effective_ids),
        "settings": {}, "full_comparisons": {}, "delta_comparisons": {},
    }
    detection_sets, eligible_sets = {}, {}
    for setting in settings:
        summary = {"controls": {}, "populations": {}, "by_dtype": {}, "by_mutation_family": {}}
        for kind in ("correct", "equivalent"):
            control_rows = [r for (_, s), r in rows.items() if s == setting and r["kind"] == kind]
            summary["controls"][kind] = {
                "rows": len(control_rows),
                "scored": sum(r["status"] == "ok" for r in control_rows),
                "false_alarms": sum(r["status"] == "ok" and r["verdict"] == "fail" for r in control_rows),
                "status_counts": dict(sorted(Counter(r["status"] for r in control_rows).items())),
            }
        for population, ids in populations.items():
            counts, pair_ids, scorable, _ = count_population(ids, by_event, setting)
            summary["populations"][population] = counts
            detection_sets[setting, population] = pair_ids
            eligible_sets[setting, population] = scorable
        for field, position, transform in (("by_dtype", 3, lambda v: v),
                                           ("by_mutation_family", 8, lambda v: v.split("#", 1)[0])):
            for label in sorted({transform(event[position]) for event in effective_ids}):
                summary[field][label] = {}
                for population, ids in populations.items():
                    selected_ids = {e for e in ids if transform(e[position]) == label}
                    summary[field][label][population] = count_population(selected_ids, by_event, setting)[0]
        result["settings"][setting] = summary
        if setting != "full":
            result["full_comparisons"][setting] = {}
    for setting in result["full_comparisons"]:
        for population, ids in populations.items():
            before = detection_sets["full", population]
            after = detection_sets[setting, population]
            common = eligible_sets["full", population] & eligible_sets[setting, population]
            transitions = Counter()
            for event in ids:
                def state(name):
                    row = by_event[event].get(name)
                    if row is None:
                        return "missing_after_kernel_crash"
                    return "%s/%s;control=%s/%s" % (row["status"], row["verdict"] or "none",
                                                      row["base_status"] or "none", row["base_verdict"] or "none")
                transitions[state("full"), state(setting)] += 1
            result["full_comparisons"][setting][population] = {
                "denominator": len(ids), "full_paired_detections": len(before),
                "setting_paired_detections": len(after), "new_paired_detections": len(after - before),
                "lost_paired_detections": len(before - after), "net_paired_detections": len(after) - len(before),
                "changed_paired_detection_decisions": len(before ^ after),
                "common_scorable_pairs": len(common),
                "new_on_common_scorable_pairs": len((after - before) & common),
                "lost_on_common_scorable_pairs": len((before - after) & common),
                "no_longer_scorable_pairs": len(eligible_sets["full", population] - eligible_sets[setting, population]),
                "newly_scorable_pairs": len(eligible_sets[setting, population] - eligible_sets["full", population]),
                "transitions": [{"full": a, "setting": b, "runs": n}
                                for (a, b), n in sorted(transitions.items())],
            }
        if setting.startswith("delta-"):
            result["delta_comparisons"][setting] = result["full_comparisons"][setting]
    return result


def summarize(paths, subset="main", expected_settings=DEFAULT_SETTINGS):
    records, sources = load_records(paths, subset)
    pinned = set(DEFAULT_INPUTS.values())
    verified = all(source["git_blob_sha1"] in pinned for source in sources)
    return {
        "schema_version": 1, "source_snapshot": ARTIFACT_COMMIT if verified else None,
        "source_pins_verified": verified, "subset": subset,
        "expected_settings": list(expected_settings),
        "counting_unit": "one current-run mutant/kernel-input pair, shared across oracle settings",
        "paired_detection_rule": "mutant status=ok and verdict=fail; correct control status=ok and verdict=pass at the same setting",
        "effective_mutant_rule": "(subject, variant) has identical=False on at least one current full-setting row in this subset",
        "denominator_rules": {
            "all_effective_mutant_runs": "all input events of effective mutants, including unchanged outputs and crash-only full rows",
            "output_producing_effective_mutant_runs": "all input events of effective mutants excluding kernel crashes; unchanged outputs retained",
            "changed_output_runs": "only current full-setting input events with identical=False; excludes unchanged and unknown/crashed outputs",
        },
        "unsupported_handling": "never a pass or a detection; fixed-population denominator retained and scorable-pair count also reported",
        "heldout_handling": "heldout is a main-row filter, never added to main",
        "sources": sources,
        "libraries": {lib: summarize_library(rows, expected_settings) for lib, rows in sorted(records.items())},
    }


def flat_rows(result):
    for lib, library in result["libraries"].items():
        for setting, data in library["settings"].items():
            for population, counts in data["populations"].items():
                yield dict(library=lib, setting=setting, subset=result["subset"], population=population,
                           effective_mutants=library["effective_mutants"],
                           **{k: v for k, v in counts.items() if not isinstance(v, dict)})


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", help="explicit T10 runs.csv files")
    parser.add_argument("--data-root", type=Path, help="root containing the pinned default CSVs; ignored with --runs")
    parser.add_argument("--expected-settings", nargs="+", default=DEFAULT_SETTINGS,
                        help="expected complete setting names (default: the nine T10 ablation settings)")
    parser.add_argument("--subset", choices=("main", "heldout", "degen"), default="main")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table", type=Path, help="flat exact-count CSV; default OUTPUT.with_suffix('.csv')")
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    data_root = args.data_root or repo
    paths = args.runs or [data_root / path for path in DEFAULT_INPUTS]
    if args.runs is None:
        for path, expected in zip(paths, DEFAULT_INPUTS.values()):
            if provenance(path)["git_blob_sha1"] != expected:
                raise ValueError("Pinned source bytes changed: %s" % path)
    result = summarize(paths, args.subset, args.expected_settings)
    if args.runs is None:
        for source, expected in zip(result["sources"], DEFAULT_INPUTS.values()):
            if source["git_blob_sha1"] != expected:
                raise ValueError("Pinned source bytes changed: %s" % source["path"])
        for source, relative_path in zip(result["sources"], DEFAULT_INPUTS):
            source["path"] = relative_path
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    table = args.table or args.output.with_suffix(".csv")
    table.parent.mkdir(parents=True, exist_ok=True)
    rows = list(flat_rows(result))
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote exact counts for %d libraries to %s and %s" % (len(result["libraries"]), args.output, table))


if __name__ == "__main__":
    main()
