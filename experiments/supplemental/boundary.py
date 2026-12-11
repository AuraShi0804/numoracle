"""Small, fixed tensor-core boundary grid using the existing numoracle rules.

This is a deterministic fixed-input check of a calibrated RZ hardware model.
It neither tests nor establishes the probabilistic mean-zero assumption.
``progress``, when supplied, receives one JSON-compatible result dictionary per
completed case. ``run`` returns a summary; a certified failure is explicitly
reported as ``status='counterexample'``. Runtime errors are saved and re-raised.
"""
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import traceback


def _serial(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serial(v) for v in value]
    return value


def _write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(_serial(value), indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def _parse_mode(text):
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = ast.literal_eval(text)
    if (not isinstance(value, (list, tuple)) or len(value) != 2 or value[0] != 'rz'
            or isinstance(value[1], bool) or not isinstance(value[1], int) or value[1] <= 0):
        raise ValueError('Boundary grid requires an explicit calibrated ("rz", positive block length); no RN/default fallback.')
    return tuple(value)


def _calibration(out):
    import re
    evidence = {}
    modes = []
    for name in ('NUMORACLE_GEMM_ACC_MODE', 'NUMORACLE_ACC_MODE'):
        if os.environ.get(name):
            modes.append(_parse_mode(os.environ[name]))
            evidence[name] = os.environ[name]
    for path in (out / 'step0.md', out.parent / 'step0.md'):
        if not path.is_file():
            continue
        data = path.read_bytes()
        match = re.search(r'\*\*acc_mode for tl.dot: (.*?)\*\*', data.decode())
        if not match:
            raise ValueError(f'Calibration file has no accumulator mode: {path}')
        modes.append(_parse_mode(match.group(1)))
        evidence.setdefault('step0', []).append(dict(path=str(path), sha256=hashlib.sha256(data).hexdigest()))
        # Keep the exact calibration text with this independent supplement.
        (out / 'calibration_evidence.md').write_bytes(data)
        break
    if not modes:
        raise ValueError('Missing step-0 calibration: supply NUMORACLE_GEMM_ACC_MODE/NUMORACLE_ACC_MODE or parent step0.md.')
    if any(m != modes[0] for m in modes):
        raise ValueError('Conflicting calibrated accumulator modes; stop before running GPU cases.')
    return modes[0], evidence


def grid(*, seeds=1, quick=False):
    """A predeclared grid. Seed indexes rotate positions; they are not random trials."""
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError('seeds must be a positive integer')
    shapes = [(32, 16)] if quick else [(32, 16), (64, 32)]
    if seeds * 2 * len(shapes) * 2 * 2 > 32:
        raise ValueError('The boundary supplement is capped at 32 cases; use seeds<=2 (<=4 in quick mode).')
    cases = []
    for seed in range(seeds):
        big = (0, 7, 8, 15)[seed % 4]
        for dtype in ('fp16', 'bf16'):
            for K, BK in shapes:
                for small_exp in (-25, -22):
                    for pattern in ('positive', 'cancel_big_terms'):
                        cases.append(dict(case_id=f'case_{len(cases):03d}', dtype=dtype,
                                          K=K, BK=BK, big_pos=big,
                                          negative_big_pos=(big + K // 2) % K,
                                          small_exp=small_exp, pattern=pattern, seed_index=seed))
    return cases


def _kernel():
    # Imports are lazy, so the fixed grid and input contract can be inspected on
    # a machine without CUDA/Triton. The kernel is the existing tc_stress notebook
    # kernel, with its language alias installed in its Python global namespace.
    import triton
    import triton.language as language
    globals()['_tl'] = language

    @triton.jit
    def dot_kernel(a_ptr, b_ptr, c_ptr, K: _tl.constexpr, BK: _tl.constexpr):
        rm = _tl.arange(0, 16)
        rn = _tl.arange(0, 16)
        acc = _tl.zeros((16, 16), dtype=_tl.float32)
        for k0 in range(0, K, BK):
            rk = k0 + _tl.arange(0, BK)
            a = _tl.load(a_ptr + rm[:, None] * K + rk[None, :])
            b = _tl.load(b_ptr + rk[:, None] * 16 + rn[None, :])
            acc = _tl.dot(a, b, acc)
        _tl.store(c_ptr + rm[:, None] * 16 + rn[None, :], acc)

    return dot_kernel


def _inputs(case):
    import torch
    K = case['K']
    # Every output element is exercised, rather than padding a lone witness with
    # 255 exactly-zero outputs. Both operand levels are normal in fp16 and bf16.
    A = torch.full((16, K), 2.0 ** -12, dtype=torch.float64)
    B = torch.full((K, 16), 2.0 ** (case['small_exp'] + 12), dtype=torch.float64)
    A[:, case['big_pos']] = 1.0
    B[case['big_pos'], :] = 1.0
    if case['pattern'] == 'cancel_big_terms':
        A[:, case['negative_big_pos']] = 1.0
        B[case['negative_big_pos'], :] = -1.0
    dtype = torch.float16 if case['dtype'] == 'fp16' else torch.bfloat16
    a, b = A.to(dtype), B.to(dtype)
    if not torch.equal(a.double(), A) or not torch.equal(b.double(), B):
        raise AssertionError('Boundary inputs must be represented exactly in the requested format.')
    return a, b


def run(out_dir, *, device='cuda', seeds=1, quick=False, progress=None):
    """Execute <=32 cases and preserve inputs, outputs, existing bounds and checks."""
    import torch
    import importlib
    from numoracle import shadow as no
    checks = importlib.import_module('numoracle.check')

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'boundary_manifest.json'
    if manifest_path.exists():
        raise FileExistsError('Boundary output already exists; choose a fresh directory to preserve evidence.')
    cases = grid(seeds=seeds, quick=quick)
    manifest = dict(status='preflight', cases=cases, fixed_inputs=True, delta=1e-6,
                    quick=quick, seed_interpretation='deterministic position rotation; no random-error inference',
                    reference='numoracle.shadow.matmul(acc="fp32", out=None)',
                    checker='numoracle.check.check_max(fixed_inputs=True)',
                    scope='conditional on the calibrated accumulator model; not a proof of hardware semantics or A1',
                    device_requested=str(device), python=platform.python_version(), torch=torch.__version__)
    _write_json(manifest_path, manifest)
    rows = []

    def save_summary(status):
        count = sum(r.get('output_elements', 0) for r in rows)
        certified = sum(r.get('certified_elements', 0) for r in rows)
        summary = dict(status=status, planned_cases=len(cases), completed_cases=len(rows),
                       pass_cases=sum(r.get('verdict') == 'pass' for r in rows),
                       fail_cases=sum(r.get('verdict') == 'fail' for r in rows),
                       inconclusive_cases=sum(r.get('verdict') == 'inconclusive' for r in rows),
                       error_cases=sum(r.get('status') == 'error' for r in rows),
                       output_elements=count, certified_elements=certified,
                       certification_coverage=certified / count if count else None,
                       acc_mode=manifest.get('acc_mode'), fixed_inputs=True,
                       max_actual_error_over_B=max((r['max_actual_error_over_B'] for r in rows
                                                    if isinstance(r.get('max_actual_error_over_B'), (int, float))), default=None),
                       raw_cases='raw/*.pt', raw_checks='checks/*.json',
                       limitation=manifest['scope'])
        _write_json(out / 'boundary_summary.json', summary)
        fields = list(dict.fromkeys(k for r in rows for k in r)) or ['case_id']
        with open(out / 'boundary_runs.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(_serial(rows))
        return summary

    try:
        mode, evidence = _calibration(out)
        manifest.update(acc_mode=list(mode), calibration=evidence)
        _write_json(manifest_path, manifest)
        dev = torch.device(device)
        if os.environ.get('TRITON_INTERPRET') == '1':
            raise RuntimeError('Boundary validation requires native CUDA execution, not TRITON_INTERPRET.')
        if dev.type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('Boundary kernel requires a CUDA GPU; a CPU run is not validation.')
        with torch.cuda.device(dev):
            cap = torch.cuda.get_device_capability(dev)
            if cap[0] < 8:
                raise RuntimeError('The fp16/bf16 boundary grid requires sm80 or newer.')
            import triton
            manifest.update(status='running', gpu=torch.cuda.get_device_name(dev),
                            compute_capability=list(cap), cuda=torch.version.cuda, triton=triton.__version__)
            _write_json(manifest_path, manifest)
            (out / 'raw').mkdir()
            (out / 'checks').mkdir()
            kernel = _kernel()
            for case in cases:
                path = out / 'raw' / (case['case_id'] + '.pt')
                a_cpu, b_cpu = _inputs(case)
                payload = dict(case=case, acc_mode=list(mode), fixed_inputs=True,
                               inputs=dict(A=a_cpu, B=b_cpu), output=None,
                               status='inputs_saved_before_execution')
                torch.save(payload, path)
                try:
                    a, b = a_cpu.to(dev), b_cpu.to(dev)
                    output = torch.zeros((16, 16), dtype=torch.float32, device=dev)
                    kernel[(1,)](a, b, output, K=case['K'], BK=case['BK'])
                    torch.cuda.synchronize(dev)
                    payload['output'] = output.detach().cpu()
                    payload['status'] = 'kernel_completed'
                    torch.save(payload, path)
                    with no.options(fixed_inputs=True, acc_mode=mode):
                        reference = no.matmul(no.shadow(a), no.shadow(b), acc='fp32', out=None)
                        report = checks.check_max(output, reference, delta=1e-6, fixed_inputs=True)
                        bound = checks.certified_bound(reference, delta=1e-6, fixed_inputs=True)
                    exact = reference.v.detach().cpu()
                    B = bound.detach().cpu()
                    error = (payload['output'].double() - exact).abs()
                    ratio = torch.where(B > 0, error / B,
                                        torch.where(error == 0, torch.zeros_like(error), torch.full_like(error, math.inf)))
                    details = report['details']
                    n = int(details['output_numel'])
                    uncertified = int(details['n_uncertified'])
                    # Ratios for uncertified elements remain in the raw tensor;
                    # they do not count as a passing certificate.
                    finite = torch.isfinite(B) & torch.isfinite(exact)
                    if reference.no_finite_bound:
                        finite = torch.zeros_like(finite)
                    worst_ratio = float(ratio[finite].max()) if bool(finite.any()) else None
                    row = dict(case, status='checked', verdict=report['verdict'],
                               inconclusive=report['verdict'] == 'inconclusive',
                               output_elements=n, certified_elements=n-uncertified,
                               uncertified_elements=uncertified,
                               certification_coverage=(n-uncertified)/n,
                               failed_elements=int(details['n_fail']),
                               max_absolute_error=float(error.max()),
                               max_actual_error_over_B=worst_ratio,
                               checker_max_ratio=details['max_ratio'],
                               no_finite_bound=bool(reference.no_finite_bound))
                    payload.update(status='checked', reference_value=exact, bound_impl=B,
                                   deterministic_error=reference.D.detach().cpu(),
                                   absolute_error=error, error_over_bound=ratio,
                                   certified_mask=finite, raw_report=report, result=row)
                    torch.save(payload, path)
                    _write_json(out / 'checks' / (case['case_id'] + '.json'), report)
                    rows.append(row)
                    _write_json(out / 'boundary_latest_case.json', row)
                    save_summary('running')
                    if progress is not None:
                        progress(_serial(row))
                except BaseException as exc:
                    payload.update(status='error', error_type=type(exc).__name__, traceback=traceback.format_exc())
                    torch.save(payload, path)
                    rows.append(dict(case, status='error', verdict=None, error_type=type(exc).__name__))
                    raise
        status = ('counterexample' if any(r.get('verdict') == 'fail' for r in rows)
                  else 'inconclusive' if any(r.get('verdict') == 'inconclusive' for r in rows)
                  else 'complete')
        manifest['status'] = status
        _write_json(manifest_path, manifest)
        return save_summary(status)
    except BaseException as exc:
        manifest.update(status='error', error_type=type(exc).__name__, traceback=traceback.format_exc())
        _write_json(manifest_path, manifest)
        save_summary('error')
        raise
