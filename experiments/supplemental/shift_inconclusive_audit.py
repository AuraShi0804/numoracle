"""Audit changed SwiGLU verdicts against selectable pinned numerical sources.

Runs old and repaired source trees in separate processes with the same saved GPU
tensors. The source-root option changes imports, never the tensor inputs, delta,
precision plan, model settings, or threshold. No kernel executes.
"""
import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--expected-shadow", required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--replayed-rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-witness", action="store_true")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.source_root.resolve()))
    import torch
    no = importlib.import_module("numoracle.shadow")
    ck = importlib.import_module("numoracle.check")
    ls = importlib.import_module("experiments.liger_subjects")
    sd = importlib.import_module("experiments.supplemental.shift_detection")
    t10 = importlib.import_module("experiments.t10.checks")
    paths = list((args.source_root / "numoracle").rglob("*.py"))
    paths += [args.source_root / p for p in ("experiments/liger_subjects.py", "experiments/t10/checks.py",
                                           "experiments/supplemental/shift_detection.py")]
    source_hashes = {str(p.relative_to(args.source_root)): digest(p) for p in sorted(paths)}
    assert source_hashes["numoracle/shadow.py"] == args.expected_shadow
    assert no.CFG["acc_mode"] == "rn"
    default_options = dict(no.CFG)
    rows = [json.loads(line) for line in args.replayed_rows.read_text().splitlines()]
    changed = [r for r in rows if r["original_verdict"] != r["verdict"]]
    controls = {r["case_id"]: r for r in changed if r["kind"] == "correct" and r["mode"] == "full"}
    assert len(controls) == 11
    meta = json.loads((args.raw_root / "meta.json").read_text())
    unchanged = {p: source_hashes[p] == old for p, old in meta["provenance"]["source_sha256"].items() if p in source_hashes}
    settings = {mode: next(s for s in t10.SETTINGS if s.name == name)
                for mode, name in (("full", "full"), ("bound_only", "A-noround"), ("fixed_input", "A-worst"))}
    args.out.mkdir(parents=True, exist_ok=False)
    evidence, outcomes, witness = [], [], None
    for case_id, control in sorted(controls.items()):
        payload = torch.load(args.raw_root / control["raw_input_path"], map_location="cpu", weights_only=False)
        inputs, input_hash = sd._raw_snapshot(payload["inputs"])
        assert input_hash == payload["input_sha256"] == control["input_sha256"]
        references = {}
        for mode, setting in settings.items():
            with t10.context(setting):
                references[mode] = ls.numoracle_ref("swiglu", inputs)
        case_changed = [r for r in changed if r["case_id"] == case_id]
        for record in case_changed:
            out = torch.load(args.raw_root / record["raw_output_path"], map_location="cpu", weights_only=False)
            outputs, output_hash = sd._raw_snapshot(out["outputs"])
            assert output_hash == record["output_sha256"] == out["output_sha256"]
            report = sd._certified(outputs, references[record["mode"]], references["full"], settings[record["mode"]])
            outcomes.append(dict(case_id=case_id, variant=record["variant"], mode=record["mode"],
                                 archived_verdict=record["original_verdict"], repaired_replay_verdict=record["verdict"],
                                 actual_verdict=report["verdict"], actual_status=report["status"],
                                 input_sha256=input_hash, output_sha256=output_hash))
        correct = torch.load(args.raw_root / control["raw_output_path"], map_location="cpu", weights_only=False)["outputs"]
        for mode, setting in settings.items():
            with t10.context(setting):
                refs = references[mode]
                N, M = sum(s.numel() for s in refs.values()), sum(s.m_int for s in refs.values())
                s = refs["c"]
                E = s.pre.E_hp()
                A = s.pre.v.abs() + E
                mask = torch.isfinite(A) & (A > s.fmt.max)
                bound = ck.certified_bound(s, delta=setting.delta, N=N)
                positions = []
                for point in mask.nonzero().tolist():
                    ix = tuple(point)
                    positions.append(dict(index=point, input_a=float(inputs["a"][ix]), input_b=float(inputs["b"][ix]),
                                          gpu_output=float(correct["c"][ix]), exact_reference=float(s.v[ix]),
                                          pre_round_E_hp=float(E[ix]), pre_round_abs_v_plus_E_hp=float(A[ix]),
                                          fp16_max=s.fmt.max, excess_above_fp16_max=float(A[ix]-s.fmt.max),
                                          deterministic_D=float(s.D.expand(s.shape)[ix]), bound_impl=float(bound[ix])))
                item = dict(case_id=case_id, mode=mode, uncertification_trigger="ordinary fp16 output rounding envelope exceeds finite range",
                            output="c", affected_positions=positions, trigger_elements=len(positions),
                            all_gpu_outputs_finite=all(bool(torch.isfinite(v).all()) for v in correct.values()),
                            all_exact_references_finite=all(bool(torch.isfinite(v.v).all()) for v in refs.values()),
                            pre_rounding_values_and_envelopes_finite=bool(torch.isfinite(A).all()),
                            bound_infinite_elements=int(torch.isinf(bound).sum()),
                            semantic_cast_tensor_flag=s.no_finite_bound,
                            intermediate_budget_supported=no.p_not_G(M) <= setting.delta/2,
                            N=N, M=M, p_not_G=float(no.p_not_G(M)), delta=setting.delta,
                            accumulator_mode=no.CFG["acc_mode"], effective_options=dict(no.CFG),
                            operation_profile="Liger ref_swiglu: explicit sigmoid fp32/triton_fast, fp32 arithmetic, ordinary fp16 cast/store",
                            archived_input_adjustments=payload["adjustments"])
                assert positions and item["all_gpu_outputs_finite"] and item["all_exact_references_finite"]
                assert item["intermediate_budget_supported"] and item["pre_rounding_values_and_envelopes_finite"]
                evidence.append(sd._safe(item))
                if args.save_witness and witness is None and mode == "full":
                    witness = dict(case=payload["case"], inputs=inputs, gpu_outputs=correct,
                                   reference_values={k:v.v for k,v in refs.items()},
                                   bounds={k:ck.certified_bound(v,delta=setting.delta,N=N) for k,v in refs.items()},
                                   c_pre_round_value=s.pre.v, c_pre_round_E_hp=E, c_pre_round_abs_v_plus_E_hp=A,
                                   c_deterministic_D=s.D, c_overflow_envelope_mask=mask,
                                   input_sha256=input_hash, output_sha256=sd._raw_snapshot(correct)[1],
                                   source_sha256=source_hashes, options=dict(no.CFG), delta=setting.delta, evidence=item)
    assert dict(no.CFG) == default_options
    assert all(digest(args.source_root / p) == value for p,value in source_hashes.items())
    summary = dict(source_root=str(args.source_root.resolve()), source_sha256=source_hashes,
                   diagnostic_script_sha256=digest(__file__), default_options=default_options,
                   original_source_matches=unchanged, distinct_correct_input_cases=len(controls),
                   distinct_changed_executions=len({(r["case_id"],r["variant"]) for r in changed}),
                   changed_rows_across_three_modes=len(changed),
                   actual_verdicts=dict(Counter(r["actual_verdict"] for r in outcomes)),
                   outcomes=outcomes, per_case_modes=evidence,
                   unchanged_thresholds=True, source_hashes_unchanged=True,
                   conclusion="Finite saved outputs and finite exact references; the uncertainty interval at the ordinary fp16 c store exceeds 65504. This violates the A3 envelope condition without proving an actual GPU overflow.")
    if witness is not None:
        torch.save(witness,args.out / "representative_witness.pt")
        summary["representative_witness_sha256"] = digest(args.out / "representative_witness.pt")
    sd._json(args.out / "audit.json", summary)
    print(json.dumps({k:summary[k] for k in ("distinct_correct_input_cases","distinct_changed_executions","changed_rows_across_three_modes","actual_verdicts")},indent=2))


if __name__ == "__main__":
    main()
