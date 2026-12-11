"""Supplemental GPU mechanisms using existing references and T10 settings only.

No numoracle rule is replaced.  The broadcast reference is the existing T10
4096-element witness, compiled faithfully below for CUDA.  FP8 uses the existing
scaled_gemm_fp8 reference and E2's native torch._scaled_mm path, without E2's
silent emulation fallback.  FP8 runs only on G4/Blackwell (compute major >= 12).

Import is safe without torch/Triton; run() requires a CUDA runtime.  Every raw
setting/variant observation is flushed to JSONL before proceeding.  Repeated
measurements of the fixed broadcast witness are not presented as independent
random-input trials.  No acceptance threshold or input is tuned after results.
"""

import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time


SETTING_NAMES = ("full", "A-noq", "A-noord", "A-worst", "A-noround", "A-naive")
FP8_SHAPES = ((16, 512, 64), (16, 4096, 64))  # M, K, N; deterministic prefix in quick mode
DELTA = 1e-6


def _clean(value):
    """Standards-compliant JSON; nonfinite diagnostics remain explicitly named."""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _write_json(path, value):
    path.write_text(json.dumps(_clean(value), indent=2, sort_keys=True) + "\n")


def _append(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_clean(value), sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _append_metrics(path, row):
    fields = ("case_id", "family", "seed", "input_family", "shape", "variant", "kind", "setting",
              "verdict", "status", "inference_mode", "fixed_inputs", "assumption_challenge",
              "hardware_contract", "accumulator_mode", "output_sha256", "differs_from_correct",
              "N", "n_certified", "n_uncertified", "certified_fraction", "error_max",
              "B_max", "B_p50", "B_p95", "B_impl_max", "B_impl_p50", "B_impl_p95",
              "max_ratio_math", "max_ratio_impl", "B_over_full_p50", "B_over_full_p95",
              "raw_artifact", "elapsed_seconds")
    flat = {key: row.get(key) for key in fields}
    for key in ("B", "B_impl", "B_over_full"):
        for stat in ("max", "p50", "p95"):
            if key + "_" + stat in flat:
                flat[key + "_" + stat] = row.get(key, {}).get(stat)
    flat["error_max"] = row.get("error", {}).get("max")
    flat["max_ratio_math"] = row.get("ratio_math", {}).get("max")
    flat["max_ratio_impl"] = row.get("ratio_impl", {}).get("max")
    flat = {key: json.dumps(value) if isinstance(value, (dict, list, tuple)) else _clean(value)
            for key, value in flat.items()}
    header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if header:
            writer.writeheader()
        writer.writerow(flat)
        stream.flush()
        os.fsync(stream.fileno())


def _hash(tensor):
    t = tensor.detach().cpu().contiguous()
    header = json.dumps({"dtype": str(t.dtype), "shape": list(t.shape)}, sort_keys=True).encode()
    # Viewing as bytes works for bf16/FP8, which NumPy cannot represent directly.
    return hashlib.sha256(header + t.reshape(-1).view(importlib.import_module("torch").uint8).numpy().tobytes()).hexdigest()


def _git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _acc_mode():
    raw = os.environ.get("NUMORACLE_GEMM_ACC_MODE") or os.environ.get("NUMORACLE_ACC_MODE")
    if raw is None:
        raise RuntimeError("FP8 requires NUMORACLE_GEMM_ACC_MODE/NUMORACLE_ACC_MODE from existing Step 0 calibration")
    mode = json.loads(raw)
    if mode == "rn":
        return mode
    if isinstance(mode, list) and len(mode) == 2 and mode[0] == "rz" and isinstance(mode[1], int) and mode[1] > 0:
        return tuple(mode)
    raise ValueError("Invalid calibrated accumulator mode: " + raw)


def _summary(tensor):
    torch = importlib.import_module("torch")
    flat = tensor.detach().double().cpu().reshape(-1)
    finite = flat[torch.isfinite(flat)]
    if not finite.numel():
        return {"max": math.inf, "p50": math.inf, "p95": math.inf, "finite_count": 0}
    return {"max": float(flat.max()), "p50": float(torch.quantile(finite, .5)),
            "p95": float(torch.quantile(finite, .95)), "finite_count": finite.numel()}


def _ratio(error, bound):
    torch = importlib.import_module("torch")
    return torch.where(bound > 0, error / bound, torch.where(error == 0, 0.0, math.inf))


def _broadcast_kernels():
    """Only a faithful CUDA implementation of the already-existing T10 witness."""
    import triton
    import triton.language as tl
    # Triton resolves symbols from the defining module when compiling the JIT AST.
    # Populate them lazily so importing this module still requires neither package.
    globals()["triton"] = triton
    globals()["tl"] = tl

    @triton.jit
    def cast_scalar(X, Q, RTZ: tl.constexpr):
        x = tl.load(X)
        if RTZ:
            q = x.to(tl.bfloat16, fp_downcast_rounding="rtz")
        else:
            q = x.to(tl.bfloat16, fp_downcast_rounding="rtne")
        tl.store(Q, q)

    @triton.jit
    def reduce_scalar(Q, O, BLOCK: tl.constexpr):
        q = tl.load(Q).to(tl.float32)
        offsets = tl.arange(0, BLOCK)
        values = tl.where(offsets < 4096, q, 0.0)
        result = tl.sum(values, axis=0)
        tl.store(O, result)

    return cast_scalar, reduce_scalar


def _broadcast_outputs(torch, device, kernels):
    cast_scalar, reduce_scalar = kernels
    x = torch.tensor([1 + 3 * 2.0 ** -9], device=device, dtype=torch.float32)
    outputs, codes = {}, {}
    for variant, rtz in (("correct", False), ("fault_rtz_scalar_conversion", True)):
        q = torch.empty_like(x, dtype=torch.bfloat16)
        out = torch.empty_like(x, dtype=torch.float32)
        cast_scalar[(1,)](x, q, RTZ=rtz)
        reduce_scalar[(1,)](q, out, BLOCK=4096, num_warps=4, enable_fp_fusion=False)
        outputs[variant] = out
        codes[variant] = q
    torch.cuda.synchronize(device)
    # A deterministic exact witness validates the GPU lowering, independently of numoracle.
    if outputs["correct"].item() != 4096 * (1 + 2.0 ** -7):
        raise RuntimeError("GPU broadcast kernel disagrees with the exact existing T10 witness")
    if codes["fault_rtz_scalar_conversion"].float().item() != 1.0:
        raise RuntimeError("RTZ conversion preflight failed")
    return {"scalar": x}, outputs, codes


def _fp8_outputs(torch, A, W):
    """Existing E2 quantization/native-call recipe, explicitly prohibiting fallback."""
    sa = (A.abs().amax() / 448.0).float().reshape(())
    sb = (W.abs().amax() / 448.0).float().reshape(())
    A8 = (A / sa).clamp(-448, 448).to(torch.float8_e4m3fn)
    W8 = (W / sb).clamp(-448, 448).to(torch.float8_e4m3fn)

    def native(a, b, scale_a, scale_b):
        out = torch._scaled_mm(a, b.t(), scale_a=scale_a, scale_b=scale_b,
                               out_dtype=torch.float32, use_fast_accum=False)
        if not torch.is_tensor(out):
            raise TypeError("Unsupported _scaled_mm return contract; no fallback is permitted")
        return out

    correct = native(A8, W8, sa, sb)
    one = torch.ones((), device=A.device, dtype=torch.float32)
    acc = native(A8, W8, one, one)
    # Existing E2 / tests.acceptance mutation: premature bf16 accumulator and scale rounding.
    # Preserve its extra bf16 store, then expose those bytes as a fp32 output.
    mutated = (acc.bfloat16().float() * (sa * sb).bfloat16().float()).bfloat16().float()
    torch.cuda.synchronize(A.device)
    return {"correct": correct, "fault_existing_bf16_scales_and_accumulator": mutated}, {
        "A8": A8, "W8": W8, "sa": sa, "sb": sb}


def _measure(torch, ck, no, S, output, setting):
    N = S.numel()
    fixed = bool(setting.flags.get("fixed_inputs", False))
    # Always retain the actual public three-state check_kernel result. A-noround is
    # exactly T10's existing bound-only setting, using the public bound check.
    report = ck.check_kernel({"Y": (output, S)}, delta=setting.delta, fixed_inputs=fixed)
    bound_check = ck.check_max(output, S, delta=setting.delta, fixed_inputs=fixed, _N=N)
    verdict = report["verdict"] if setting.rounded else bound_check["verdict"]
    B = S.bound(N, setting.delta, fixed_inputs=fixed)
    Bi = ck.certified_bound(S, setting.delta, fixed_inputs=fixed, N=N)
    error = (output.double() - S.v).abs()
    certifiable = torch.isfinite(S.v) & torch.isfinite(B) & torch.isfinite(Bi)
    if S.no_finite_bound:
        certifiable = torch.zeros_like(certifiable)
    if setting.rounded and S.pre is not None:
        certifiable &= torch.isfinite(ck.certified_bound(S.pre, setting.delta, fixed_inputs=fixed, N=N))
    return dict(verdict=verdict, kernel_verdict_including_interval=report["verdict"],
                N=N, M_int=S.m_int, n_certified=int(certifiable.sum()),
                n_uncertified=int((~certifiable).sum()), certified_fraction=float(certifiable.double().mean()),
                B=_summary(B), B_impl=_summary(Bi), error=_summary(error),
                ratio_math=_summary(_ratio(error, B)), ratio_impl=_summary(_ratio(error, Bi)),
                check_kernel=report, check_max=bound_check), B, Bi


def run(out_dir, *, device="cuda", seeds=5, quick=False, progress=None):
    """Return raw observation rows; append each row to mechanisms_cases.jsonl.

    The fixed-input broadcast contract can trigger a hard stop with a saved witness.
    Native FP8's opcode contract is conditional on a model calibrated on tl.dot,
    so its failures are preserved as diagnostics, never relabelled proved bugs.
    """
    import torch
    import triton
    no = importlib.import_module("numoracle.shadow")
    ck = importlib.import_module("numoracle.check")
    refs = importlib.import_module("numoracle.refs")
    existing = importlib.import_module("experiments.t10.cpu_ablation")
    t10 = importlib.import_module("experiments.t10.checks")
    gen = importlib.import_module("tests.emulations").gen
    if seeds < 1:
        raise ValueError("seeds must be >= 1")
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("This is a GPU experiment; CPU emulation is not a fallback")
    target = torch.device(device)
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    device = str(target)
    torch.cuda.set_device(target)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    journal = root / "mechanisms_cases.jsonl"
    if journal.exists() and journal.stat().st_size:
        raise FileExistsError("Use a fresh output directory; silently combining runs is not allowed")
    cap = torch.cuda.get_device_capability(device)
    name = torch.cuda.get_device_name(device)
    g4 = cap[0] >= 12
    settings = tuple(s for s in t10.SETTINGS if s.name in SETTING_NAMES)
    if tuple(s.name for s in settings) != SETTING_NAMES:
        raise RuntimeError("Pinned T10 settings differ from the preregistered setting list")
    nokeys_config, nokeys_sound = existing.SETTINGS["A-nokeys"]
    broadcast_settings = settings + (t10.Setting("A-nokeys", sound=nokeys_sound),)
    used_seeds = 1 if quick else seeds
    shapes = FP8_SHAPES[:1] if quick else FP8_SHAPES
    manifest = dict(schema_version=1, status="running", source_commit=_git_sha(),
                    source_file_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    torch=torch.__version__, triton=triton.__version__, python=platform.python_version(),
                    cuda=torch.version.cuda, gpu=name, capability=cap,
                    seeds=list(range(used_seeds)), fp8_shapes=shapes, settings=SETTING_NAMES,
                    broadcast_settings=[s.name for s in broadcast_settings],
                    delta=DELTA, broadcast_unique_cases=1, native_fp8_enabled=g4,
                    reference_sources=["experiments.t10.cpu_ablation.broadcast_case",
                                       "numoracle.refs.scaled_gemm_fp8"],
                    input_families=["existing fixed broadcast witness", "tests.emulations.gen:gauss/outlier"],
                    fp8_opcode_contract="conditional: tl.dot calibration does not prove torch._scaled_mm semantics",
                    negative_control="A-naive is intentionally unsound; failure is not a theorem counterexample",
                    probabilistic_interpretation="RN structured-input rejection may challenge A1; not automatically a kernel fault",
                    threshold_tuning=False, fallback_allowed=False)
    _write_json(root / "mechanisms_manifest.json", manifest)
    _write_json(root / "meta.json", manifest)
    rows = []
    started = time.time()

    def emit(row):
        row["elapsed_seconds"] = time.time() - started
        _append(journal, row)
        _append_metrics(root / "mechanisms_metrics.csv", row)
        rows.append(row)
        if progress:
            progress("[mechanisms] " + row.get("case_id", row.get("family", "")) +
                     " " + row.get("setting", "") + " " + row.get("variant", "") +
                     " " + row.get("verdict", row.get("status", "")))

    def evaluate_case(case, inputs, outputs, auxiliary, builder, mode, deterministic_contract, case_settings):
        input_hashes = {key: _hash(value) for key, value in inputs.items()}
        aux_hashes = {key: _hash(value) for key, value in auxiliary.items()}
        output_cpu = {key: value.detach().float().cpu().clone() for key, value in outputs.items()}
        hashes = {key: _hash(value) for key, value in outputs.items()}
        raw_dir = root / "raw"
        raw_dir.mkdir(exist_ok=True)
        raw_path = raw_dir / (case["case_id"] + ".pt")
        torch.save(dict(case=case, inputs={k: v.detach().cpu() for k, v in inputs.items()},
                        outputs={k: v.detach().cpu() for k, v in outputs.items()},
                        auxiliary={k: v.detach().cpu() for k, v in auxiliary.items()},
                        input_sha256=input_hashes, output_sha256=hashes, auxiliary_sha256=aux_hashes), raw_path)
        baseline, center_hash = None, None
        for setting in case_settings:
            with t10.context(setting), no.options(acc_mode=mode):
                S = builder(setting)
                current_center = _hash(S.v)
                if center_hash is not None and current_center != center_hash:
                    raise RuntimeError("Exact reference center changed across settings")
                center_hash = current_center
                for variant, output in output_cpu.items():
                    metrics, B, Bi = _measure(torch, ck, no, S, output, setting)
                    if setting.name == "full":
                        baseline = B.detach().clone()
                    metrics["B_over_full"] = _summary(_ratio(B, baseline))
                    row = dict(case, setting=setting.name, setting_flags=setting.flags,
                               rounded_check_enabled=setting.rounded, fixed_inputs=S.fixed_inputs,
                               sound_setting_under_declared_model=setting.sound,
                               inference_mode="fixed-input" if S.fixed_inputs else "probabilistic-model",
                               variant=variant, kind="correct" if variant == "correct" else "synthetic_precision_plan_fault",
                               fault_is_historical_bug=False,
                               differs_from_correct=hashes[variant] != hashes["correct"],
                               input_sha256=input_hashes, auxiliary_sha256=aux_hashes,
                               output_sha256=hashes[variant], exact_center_sha256=center_hash,
                               raw_artifact=str(raw_path.relative_to(root)),
                               accumulator_mode=mode, status="ok", **metrics)
                    emit(row)
                    if (variant == "correct" and S.fixed_inputs and deterministic_contract
                            and metrics["verdict"] == "fail"):
                        torch.save(dict(inputs={k: v.detach().cpu() for k, v in inputs.items()},
                                        outputs=output_cpu, auxiliary={k: v.detach().cpu() for k, v in auxiliary.items()},
                                        v=S.v.cpu(), B=B.cpu(), B_impl=Bi.cpu(), row=row),
                                   root / "MECHANISM_COUNTEREXAMPLE.pt")
                        _write_json(root / "MECHANISM_COUNTEREXAMPLE.json", row)
                        raise RuntimeError("Correct fixed-input broadcast rejected; witness saved; stopped")

    try:
        inputs, outputs, auxiliary = _broadcast_outputs(torch, device, _broadcast_kernels())

        def build_broadcast(setting):
            # Existing reference, unchanged. Outer t10.context supplies all six switches.
            # A-nokeys reuses T10's configured('nokeys') implementation; no new rule.
            return existing.broadcast_case(nokeys_config if setting.name == "A-nokeys" else {})[3]

        evaluate_case(dict(family="existing_broadcast_reduce", case_id="broadcast_4096_fixed", seed=0,
                           shape=[4096], assumption_challenge=True,
                           execution_backend="Triton CUDA-core faithful existing T10 witness",
                           precision_plan="one bf16 scalar conversion; shared 4096 times; fp32 reduction/output",
                           hardware_contract="RN CUDA-core primitives; no Tensor Core"),
                      inputs, outputs, auxiliary, build_broadcast, "rn", True, broadcast_settings)

        if not g4:
            emit(dict(family="existing_fp8_gemm", status="skipped", verdict="inconclusive",
                      reason="FP8 GEMM restricted to G4/compute major >=12; A100 is not run"))
        else:
            mode = _acc_mode()  # no invented/default truncation period
            manifest["fp8_calibrated_mode"] = mode
            _write_json(root / "mechanisms_manifest.json", manifest)
            for M, K, N in shapes:
                for seed in range(used_seeds):
                    family = ("gauss", "outlier")[seed % 2]
                    A = gen(family, (M, K), seed).to(device)
                    W = gen("gauss", (N, K), seed + 100, .02).to(device)
                    case = dict(family="existing_fp8_gemm", case_id=f"fp8_{M}_{K}_{N}_{family}_{seed}",
                                seed=seed, shape=[M, K, N], input_family=family, assumption_challenge=False,
                                execution_backend="native torch._scaled_mm CUDA; no emulation fallback",
                                precision_plan="existing scaled_gemm_fp8 accuracy/tensor scales; fp32 output",
                                hardware_contract="conditional_unvalidated_for_this_opcode")
                    try:
                        outputs, auxiliary = _fp8_outputs(torch, A, W)
                    except Exception as exc:
                        emit(dict(case, status="native_fp8_error", verdict="inconclusive", error=repr(exc)))
                        raise  # do not silently skip incompatible native kernels
                    Ac, Wc = A.cpu(), W.cpu()

                    def build_fp8(setting):
                        return refs.scaled_gemm_fp8(no.shadow(Ac), no.shadow(Wc),
                                                    "tensor", quantize=True, out="fp32")

                    evaluate_case(case, {"A": A, "W": W}, outputs, auxiliary, build_fp8, mode, False, settings)
        manifest.update(status="complete", rows=len(rows), elapsed_seconds=time.time() - started)
    except Exception as exc:
        manifest.update(status="stopped", error=repr(exc), rows=len(rows), elapsed_seconds=time.time() - started)
        _write_json(root / "mechanisms_manifest.json", manifest)
        _write_json(root / "meta.json", manifest)
        raise
    _write_json(root / "mechanisms_manifest.json", manifest)
    _write_json(root / "meta.json", manifest)
    return rows
