# Historical bug pipeline under the accepted numoracle

This reuses the user's existing `historical_bugs_v21_followup_colab.ipynb`
pipeline. It is not a second implementation of the seven historical studies.
The original notebook SHA256 is
`f313d749e7c190291eaa34c6c63f5f611be20123bfa00017ec95660435ca25b9`.
Its embedded payload and all source-file hashes were verified before extraction.

`frozen_sources.zip` contains 80 upstream source, test, license and case-metadata
files, including the before/after revisions for Liger #1329, #1498, #1433,
#986, #92 and Unsloth #10616, #10617. All 14 before/after license files are
retained. `cases.json` and `manifest.json` in the archive identify revisions
and individual source hashes. Archive SHA256:
`c36216cb4b4211ffcd9c58d4e63496208bcd2302e2cec29036e4fe4dbb1637b7`.
The loader verifies the archive and each file before using the extracted copy
under `third_party/`. No old numoracle implementation or old result is bundled.

The experiment modules import this checkout's `numoracle`. The accepted A5
rules and 8N lambda are used without mathematical changes. Each physical
kernel invocation shares one `check_kernel` budget across all its outputs.
CE target-entry diagnostics use that same N and distinguish mathematical B
from the implemented B_impl. Historical LN's eps=1e-5 is isolated from the
main Liger campaign's eps=1e-6; importing these adapters cannot mutate it.

The original fair/hindsight/tied calibrations, independent seed partitions,
before/after pairing, native test bodies, and v2.1 HF float-offset diagnostics
are preserved. #92 accuracy is a real-bug evaluation; strict HF parity is a
separate specification diagnostic and is excluded from the primary detection
table. Reports label it `specification_diagnostic_only`. Errors, skips, partial
calibrations and all baseline false alarms remain visible, with tolerance
witnesses in `checks.jsonl` and `baseline_false_alarm_audit.csv`.

Run on G4 or A100 through `notebooks/historical_bugs_colab.ipynb`, or:

```bash
python -m experiments.colab_run --study historical_bugs --out /content/results/historical_full
```

The shared entry point runs step 0 first. Use a fresh output directory. Add
`--quick` for a smoke run; default is full (20 evaluation seeds per random
configuration, with the original deterministic exceptions). Calibrations use
Gaussian seeds 1000–1009 and are never pooled with evaluation seeds 0–19.
Old layout kernels run in isolated subprocesses. JSD retains the original
conditional RN cuBLAS accumulation assumption; SSD tl.dot calibration is not
silently reused for it.

Budget exhaustion writes partial data and a nonzero exit. A certified failure
on a correct accuracy control saves `COUNTEREXAMPLE_n.md` plus tensors and
stops. Strict #92 HF parity is a diagnostic contract mismatch, not that control.
Check both `meta.json` and `completion.json`, plus `errors.json` and
`native_tests.jsonl`, before treating a GPU run as complete. Native execution
errors and incomplete experiments are never counted as passes. The time
targets (quick <=5 min / full <=60 min excluding installation) still require
G4/A100 measurement.

CPU tests cover source integrity, references, layout copies, calibration
separation, native argument wiring, whole-output budgets, and witness/STOP
handling. They do not execute CUDA kernels or establish a historical bug
detection rate. Results generated with old commit 093a73a are archival only.
