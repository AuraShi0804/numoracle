"""Colab-only orchestration. No overrides of numoracle's formulas or flags."""
import argparse
import ast
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str)+'\n')
    tmp.replace(path)


def calibrated_mode(text):
    match = re.search(r'\*\*acc_mode for tl.dot: (.*?)\*\*', text)
    if not match:
        raise ValueError('Step 0 did not record acc_mode; no fallback is allowed.')
    mode = ast.literal_eval(match.group(1)) if match.group(1) != 'rn' else 'rn'
    if (not isinstance(mode, (tuple, list)) or len(mode) != 2 or mode[0] != 'rz'
            or not isinstance(mode[1], int) or isinstance(mode[1], bool) or mode[1] <= 0):
        raise ValueError('This supplement requires an explicit calibrated RZ alignment model; inspect step0.md.')
    return tuple(mode)


def _result_status(name, path, result):
    candidates = ('meta.json', 'boundary_summary.json', 'mechanisms_manifest.json', 'summary.json', 'mechanisms_summary.json')
    for candidate in candidates:
        f = path/candidate
        if f.exists():
            obj = json.loads(f.read_text())
            if isinstance(obj, dict) and 'status' in obj:
                return str(obj['status'])
    if isinstance(result, dict) and 'status' in result:
        return str(result['status'])
    return 'returned_without_completion_evidence'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--study', choices=('all', 'mechanisms', 'shift_detection', 'boundary'), default='all')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'session.json').exists():
        raise RuntimeError('Use a new output directory. Existing evidence will not be overwritten.')
    selected = ['boundary', 'mechanisms', 'shift_detection'] if args.study == 'all' else [args.study]
    start = time.monotonic()
    record = dict(status='starting', selected=selected, quick=args.quick, seeds=args.seeds, studies={},
                  boundary_position_count=1 if args.quick else 2,
                  model_scope='calibrated conditional model; Step 0 is not a hardware proof',
                  fp8_scope='G4 only; tl.dot calibration does not validate the _scaled_mm opcode')

    def save():
        record['elapsed_sec'] = time.monotonic()-start
        atomic_json(out/'session.json', record)

    def progress(value):
        print(json.dumps(value, ensure_ascii=False, default=str), flush=True)

    save()
    try:
        # Predeclare all boundary cases before calibration or measured kernels.
        if 'boundary' in selected:
            from .boundary import grid
            atomic_json(out/'boundary_grid_before_run.json', grid(seeds=record['boundary_position_count'], quick=args.quick))
        with (out/'step0.log').open('w') as log:
            calibration = subprocess.run([sys.executable, '-u', '-m', 'experiments.step0', '--out', str(out)],
                                         stdout=log, stderr=subprocess.STDOUT, timeout=600)
        record['calibration_exit_code'] = calibration.returncode
        if calibration.returncode:
            raise RuntimeError('Step 0 failed; inspect step0.log. Experiment cases were not run.')
        mode = calibrated_mode((out/'step0.md').read_text())
        record['effective_acc_mode'] = list(mode)
        for key in ('NUMORACLE_ACC_MODE', 'NUMORACLE_GEMM_ACC_MODE'):
            os.environ[key] = json.dumps(mode)
        record['status'] = 'running'
        save()
        progress(dict(calibrated_acc_mode=mode, selected=selected))
        for name in selected:
            path = out/name
            record['studies'][name] = dict(status='running')
            save()
            try:
                module = importlib.import_module('experiments.supplemental.'+name)
                result = module.run(path, device='cuda', quick=args.quick,
                                    seeds=record['boundary_position_count'] if name == 'boundary' else args.seeds,
                                    progress=progress)
                status = _result_status(name, path, result)
                record['studies'][name] = dict(status=status)
            except Exception as exc:
                (out/(name+'_error.txt')).write_text(traceback.format_exc())
                record['studies'][name] = dict(status='error', error_type=type(exc).__name__)
                progress(dict(study=name, error_type=type(exc).__name__, detail_file=name+'_error.txt'))
            save()
        accepted = {'complete', 'completed', 'complete_with_skips', 'completed_with_skips'}
        complete = all(s['status'] in accepted for s in record['studies'].values())
        record['status'] = 'complete' if complete else 'stopped_or_needs_review'
        record['complete'] = complete
        # Successful completion means data were collected, not that a model was proved.
        record['paper_eligible'] = complete and not args.quick
        save()
        return 0 if complete else 2
    except BaseException as exc:
        record.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'error',
                      complete=False, paper_eligible=False, error_type=type(exc).__name__)
        (out/'session_error.txt').write_text(traceback.format_exc())
        save()
        raise


if __name__ == '__main__':
    raise SystemExit(main())
