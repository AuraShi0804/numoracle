# Addendum 5 implementation notes

The authoritative rules are the user-supplied `TASK1_addendum_5.md`; this file explains API use and integration.

- Revised A5.1 (Claude/user decision, 2026-10-05): ordinary rounding/casts use
  c = u(abs(v) + E_hp) + eta, with eta in the component, as in Addendum 4. Quantization
  keeps its subnormal half-spacing and fp32 division eta in E; the Addendum 4 flush variance is restored.
  RN accumulation alone retains c_acc = u exp(nu)(Shat + n eta), P = n c_acc^2,
  W = n c_acc, D += n eta. RZ retains D += 2 n eta. A5.4 semantic casts are unchanged.
- A5.10 adds max(eta, 2^-96) to all unary LIB profile bounds and fast division, in D.
  Both profiles share the rule. Correctly rounded accurate sqrt and RN division have
  no LIB term and retain ordinary rounding (A5.8); the approximate sqrt profile uses the LIB floor.
  Step 0 includes signed inputs through +/-100 and reports true output overflow separately;
  nonfinite outputs for representable references fail calibration rather than being filtered out.
- `Shadow.dorig` retains error provenance folded into D; ordered products inspect `orig() | dorig`.
- `fixed_inputs` is saved at construction and propagated through operations. Checks default to this saved mode.
  An explicit different mode raises `ValueError`; two operands with different construction modes cannot be combined.
- `check_kernel({name: (output, shadow), ...}, delta=...)` uses one N_tot and one delta budget for all certified checks.
  The reported M_int sums per-output conservative counts; shared ancestors may be counted more than once, never
  subtracted merely because they share an op name. Accumulation event counts include the full reduction length.
- `Shadow.bound()` remains the mathematical B. `check.certified_bound()` returns B_impl, including A5.6's float64
  allowance. `check_max` and `check_rounded` use B_impl; interval endpoints take one outward float64 step before RN.
- A semantic cast above its format's finite range records `no_finite_bound`; that state propagates and makes
  both certified checks fail closed. No optional semantic-cast tightening was introduced.
- The existing correctly-rounded `sqrt` path (`accurate`) uses ordinary rounding. Approximate sqrt/rsqrt use their
  library profiles. This is the A5.8 correction to Table 2 wording, not a change to those math rules.
- The final multiplier is sqrt(2 ln(8N/delta)); this supersedes the printed 4N in Addendum 4 §1 (A5.8).
- `step0.pick_acc_mode` uses two-sided mean/SE checks. Unsupported positive bias, missing/nonfinite evidence, or
  a negative bias not covered by any supported common block profile raises an error. The CLI writes the evidence
  and STOP decision to step0.md before exiting. This remains an empirical diagnostic, not a proof of hardware semantics.

The original A5-only path restriction deferred harness and root-spec edits to user step 2. That authorized
integration on `codex/work` now calls `check_kernel` once over every output in `experiments/oracles.py`.
Per-output diagnostics, saved witnesses, audit bounds and the complete-check timing entry use the same
whole-call N_tot and B_impl. Statistical diagnostics remain per output. Addendum 4 explicitly marks 4N
superseded by 8N and states the correctly-rounded sqrt premise. `results/A5_summary.md` retains step 1
validation; `results/A5_integration_summary.md` records the merge and its CPU gate.
