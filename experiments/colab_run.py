"""One GPU session: calibration, campaign, CPU reports, then a complete results archive.

Output directories are unique; quick/full results are never merged or overwritten.
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def run_logged(command, path, timeout, env=None):
    start = time.monotonic()
    with open(path, 'w') as log:
        p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        # mutation.py handles its own time budget and persists partial data on SIGTERM.
        import threading
        timer = threading.Timer(timeout, p.terminate)
        timer.start()
        try:
            for line in p.stdout:
                log.write(line); log.flush()
                print(line, end='', flush=True)
            code = p.wait()
        finally:
            timer.cancel()
    return dict(command=command, exit_code=code, elapsed_sec=time.monotonic()-start)


def calibrated_env(out):
    """Pass Step 0's calibrated tl.dot accumulator mode to the campaign (vLLM tl.dot, tensor-core GEMMs)."""
    import ast, os, re
    env = dict(os.environ)
    text = (out / 'step0.md').read_text() if (out / 'step0.md').exists() else ''
    m = re.search(r'\*\*acc_mode for tl.dot: (.*?)\*\*', text)
    if m:
        mode = 'rn' if m.group(1) == 'rn' else list(ast.literal_eval(m.group(1)))
        env['NUMORACLE_ACC_MODE'] = env['NUMORACLE_GEMM_ACC_MODE'] = json.dumps(mode)
    return env


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--study', choices=['liger', 'vllm_ssd', 'unsloth', 'historical_bugs'], default='liger')
    ap.add_argument('--out', required=True)
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'session.json').exists():
        raise SystemExit('Existing session: select a new output directory.')
    start = time.monotonic()
    record = dict(study=args.study, mode='quick' if args.quick else 'full', started_utc=datetime.now(timezone.utc).isoformat(), steps=[])
    def save():
        record['wall_sec'] = time.monotonic()-start
        (out / 'session.json').write_text(json.dumps(record, indent=2))
    save()
    # Kernel math profiles must pass before any study is run. Step0 records torch/triton/CUDA/GPU provenance.
    cal = run_logged([sys.executable, '-m', 'experiments.step0', '--out', str(out)], out / 'step0.log', 270)
    record['steps'].append(cal); save()
    if cal['exit_code']:
        record['status'] = 'STOP: calibration failed'; save()
        raise SystemExit(cal['exit_code'])
    budget = max(.05, ((270 if args.quick else 3300) - record['wall_sec']) / 60)
    command = [sys.executable, '-m', 'experiments.mutation', '--subjects', args.study, '--device', 'cuda',
               '--seeds', '20', '--out', str(out), '--budget-min', str(budget)]
    if args.quick:
        command += ['--quick']
    if args.study == 'liger':
        command += ['--ce-reductions', 'mean,none']
    if args.study == 'historical_bugs':
        command = [sys.executable, '-m', 'experiments.historical.cli', '--out', str(out),
                   '--budget-sec', str(budget*60)]
        if args.quick: command += ['--quick']
    campaign = run_logged(command, out / 'campaign.log', 285 if args.quick else 3450, env=calibrated_env(out))
    record['steps'].append(campaign)
    record['status'] = 'completed process' if campaign['exit_code'] == 0 else 'STOP: campaign failed'
    save()
    if args.study == 'liger' and campaign['exit_code'] == 0:
        remaining = (295 if args.quick else 3550) - (time.monotonic()-start)
        if remaining > 30:
            command = [sys.executable, '-m', 'experiments.cost', '--device', 'cuda', '--out', str(out),
                       '--budget-sec', str(min(240, remaining-15))]
            if args.quick: command += ['--quick', '--repeats', '3']
            cost = run_logged(command, out/'cost.log', remaining-5)
            record['steps'].append(cost)
            if cost['exit_code']:
                record['status'] = 'STOP: cost measurement failed'; save()
                raise SystemExit(cost['exit_code'])
        else:
            run_logged([sys.executable, '-m', 'experiments.cost', '--device', 'cpu', '--out', str(out)], out/'cost.log', 15)
            record['cost_status'] = 'GPU timing skipped: session budget exhausted'
        save()
    print('[colab] Inspect meta.json stopped/done fields before treating a run as complete.', flush=True)
    raise SystemExit(campaign['exit_code'])


if __name__ == '__main__':
    main()
