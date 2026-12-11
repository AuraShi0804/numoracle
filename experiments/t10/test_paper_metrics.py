"""CPU-only semantic regression tests for the published T10 aggregation."""

import csv
import tempfile
import unittest
from pathlib import Path

from . import paper_metrics as pm


SETTINGS = ("full", "A-naive", "delta-1e-3", "delta-1e-9")


def fixture():
    rows = []
    for seed in range(4):
        base = dict(library="example", phase="main", subject="kernel", dtype="fp16",
                    shape="4x8", seed=str(seed), data="random", config="{}",
                    heldout=str(seed == 0))
        for setting in SETTINGS:
            control_status = "unsupported_at_delta" if seed == 0 and setting == "delta-1e-9" else "ok"
            control_verdict = ("" if control_status != "ok" else
                               "fail" if seed == 0 and setting == "A-naive" else "pass")
            row = dict(base, setting=setting, variant="correct", kind="correct", identical="",
                       status=control_status, verdict=control_verdict,
                       base_status=control_status, base_verdict=control_verdict)
            rows.append(row)
            if seed == 3:
                if setting == "full":
                    rows.append(dict(base, setting="full", variant="change#1", kind="mutant",
                                     identical="", status="crash", verdict="", base_status="", base_verdict=""))
                continue
            fail = seed == 0 or (seed == 1 and setting in ("delta-1e-3", "A-naive"))
            rows.append(dict(row, variant="change#1", kind="mutant", identical=str(seed == 2),
                             verdict="fail" if fail and control_status == "ok" else control_verdict))
            if seed == 0 and setting in ("full", "A-naive"):
                rows.append(dict(row, variant="equiv#1", kind="equivalent", identical="True"))
        if seed == 0:
            rows.append(dict(base, setting="full", variant="always_crash#1", kind="mutant",
                             identical="", status="crash", verdict="", base_status="", base_verdict=""))
    return rows


class PaperMetricsTest(unittest.TestCase):
    def result(self, rows=None, subset="main"):
        rows = fixture() if rows is None else rows
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.csv"
            keys = sorted(set().union(*(row.keys() for row in rows)))
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=keys)
                writer.writeheader()
                writer.writerows(rows)
            return pm.summarize([path], subset, SETTINGS)

    def test_population_and_paired_counts(self):
        lib = self.result()["libraries"]["example"]
        self.assertEqual(lib["effective_mutants"], 1)
        self.assertEqual(lib["all_mutant_events"], 5)
        self.assertEqual(lib["all_effective_mutant_runs"], 4)
        self.assertEqual(lib["output_producing_effective_mutant_runs"], 3)
        self.assertEqual(lib["changed_output_runs"], 2)
        self.assertEqual(lib["unchanged_effective_mutant_runs"], 1)
        self.assertEqual(lib["unknown_output_effective_mutant_runs"], 1)
        for population, denominator in zip(pm.POPULATIONS, (4, 3, 2)):
            counts = lib["settings"]["full"]["populations"][population]
            self.assertEqual((counts["paired_detections"], counts["denominator"]), (1, denominator))
        naive = lib["settings"]["A-naive"]["populations"]["changed_output_runs"]
        self.assertEqual(naive["raw_rejections"], 2)
        self.assertEqual(naive["paired_detections"], 1)
        self.assertEqual(naive["pair_exclusions"], {"control_did_not_pass": 1})

    def test_delta_gains_support_losses_and_partition(self):
        lib = self.result()["libraries"]["example"]
        loose = lib["delta_comparisons"]["delta-1e-3"]["changed_output_runs"]
        self.assertEqual((loose["new_paired_detections"], loose["lost_paired_detections"]), (1, 0))
        tight = lib["delta_comparisons"]["delta-1e-9"]["changed_output_runs"]
        self.assertEqual(tight["lost_paired_detections"], 1)
        self.assertEqual(tight["lost_on_common_scorable_pairs"], 0)
        self.assertEqual(tight["no_longer_scorable_pairs"], 1)
        for comparison in lib["delta_comparisons"].values():
            for counts in comparison.values():
                self.assertEqual(sum(cell["runs"] for cell in counts["transitions"]), counts["denominator"])
                self.assertEqual(counts["net_paired_detections"],
                                 counts["new_paired_detections"] - counts["lost_paired_detections"])

    def test_csv_boolean_encodings_and_archived_metadata(self):
        original = self.result()["libraries"]
        rows = fixture()
        for row in rows:
            row["identical"] = {"True": "1", "False": "0", "": ""}[row["identical"]]
            row.update(archived_identical="False", archived_full_verdict="fail",
                       baseline_comparison="nondeterministic_kernel_output")
        self.assertEqual(self.result(rows)["libraries"], original)
        for value in (False, "False", "0"):
            self.assertIs(pm.flag(value), False)
        self.assertIsNone(pm.flag(""))
        with self.assertRaises(ValueError):
            pm.flag("maybe")

    def test_heldout_filter_does_not_add_runs_to_main(self):
        result = self.result(subset="heldout")["libraries"]["example"]
        self.assertEqual(result["all_effective_mutant_runs"], 1)
        self.assertEqual(result["settings"]["full"]["controls"]["correct"]["rows"], 1)
        self.assertEqual(self.result()["libraries"]["example"]["all_effective_mutant_runs"], 4)

    def test_duplicate_incomplete_bad_control_and_unknown_status_rejected(self):
        rows = fixture()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.result(rows + [dict(rows[0])])
        with self.assertRaisesRegex(ValueError, "setting rows"):
            self.result([row for row in rows if not (row["variant"] == "change#1"
                        and row["setting"] == "delta-1e-3" and row["seed"] == "0")])
        rows = fixture()
        rows[1]["base_verdict"] = "fail"
        with self.assertRaisesRegex(ValueError, "paired-control"):
            self.result(rows)
        rows = fixture()
        rows[1]["status"] = "mystery"
        with self.assertRaisesRegex(ValueError, "unexpected status"):
            self.result(rows)

    def test_empty_scorable_population_is_null_not_zero_percent(self):
        rows = fixture()
        for row in rows:
            if row["setting"] == "delta-1e-9":
                row.update(status="unsupported_at_delta", verdict="",
                           base_status="unsupported_at_delta", base_verdict="")
        counts = self.result(rows)["libraries"]["example"]["settings"]["delta-1e-9"]["populations"]["changed_output_runs"]
        self.assertEqual(counts["paired_detection_percent"], 0.0)
        self.assertIsNone(counts["percent_among_scorable_pairs"])
        self.assertIsNone(counts["raw_rejection_percent_among_scored_mutants"])

    def test_complete_setting_loss_malformed_crash_and_nonbinary_status_rejected(self):
        with self.assertRaisesRegex(ValueError, "Campaign settings differ"):
            self.result([row for row in fixture() if row["setting"] != "delta-1e-9"])
        rows = fixture()
        next(row for row in rows if row["status"] == "crash")["identical"] = "False"
        with self.assertRaisesRegex(ValueError, "malformed crash"):
            self.result(rows)
        rows = fixture()
        next(row for row in rows if row["status"] == "unsupported_at_delta")["verdict"] = "pass"
        with self.assertRaisesRegex(ValueError, "unscored status"):
            self.result(rows)

    def test_arbitrary_sources_do_not_claim_pinned_snapshot(self):
        result = self.result()
        self.assertIsNone(result["source_snapshot"])
        self.assertFalse(result["source_pins_verified"])


if __name__ == "__main__":
    unittest.main()
