"""Colab session lifecycle. Credentials are provided by Colab Secrets in memory."""
import ast
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from experiments.t10.baseline import FINAL_G4, unpack, Baseline, freeze_policies
from experiments.t10.storage import mirror, results_zip, push_zip, atomic_json


def prepare_baselines(drive, destination, libraries):
    """Validate all prerequisites before spending GPU time."""
    drive, destination = Path(drive), Path(destination)
    missing = []
    for lib in libraries:
        candidates = sorted(drive.glob(FINAL_G4[lib]+'*.zip'))
        if not candidates:
            missing.append(FINAL_G4[lib]+'.zip')
            continue
        if len(candidates) != 1:
            raise ValueError(f'Multiple final {lib} archives found; leave one canonical copy in baselines/')
        unpack(candidates[0], destination/lib, lib)
        baseline = Baseline(destination/lib, lib)
        freeze_policies(baseline)
        print('Validated final baseline:', lib, len(baseline.rows), 'runs', flush=True)
    if missing:
        raise FileNotFoundError('请把这些最终 G4 ZIP 放到 Drive/numoracle_t10/baselines：\n'+'\n'.join(missing))


def deliver_results(out, checkpoint, drive_root, name, repo, source, token, publish=True):
    """Drive is the durable result; optional GitHub delivery cannot fail a run."""
    out, checkpoint, drive_root = Path(out), Path(checkpoint), Path(drive_root)
    mirror(out, checkpoint)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    archive = results_zip(out, out.parent/(name+'_'+stamp+'.zip'))
    delivery = drive_root/'results'; delivery.mkdir(parents=True, exist_ok=True)
    drive_archive = delivery/archive.name
    shutil.copy2(archive, drive_archive)
    print('Results ZIP saved to Drive:', drive_archive, flush=True)
    try:
        receipt = push_zip(archive, repo, source, token) if publish else []
        status = dict(status='uploaded' if publish else 'disabled', receipts=receipt,
                      drive_archive=str(drive_archive))
        for p in receipt:
            print('GitHub result:', p['url'], flush=True)
    except Exception as exc:
        # Do not serialize exception text or credentials. A read-only GH_TOKEN
        # can clone the private source but cannot upload to the results branch.
        status = dict(status='warning', error_type=type(exc).__name__,
                      http_status=getattr(exc, 'code', None), drive_archive=str(drive_archive),
                      reason='github_upload_failed_drive_results_retained',
                      hint='Check GH_TOKEN Contents write permission; no GPU rerun is needed.')
        print('WARNING: GitHub 推送失败；结果 ZIP 已保存到 Drive：', drive_archive,
              '。请检查 GH_TOKEN 的 Contents 写权限；此警告不影响实验状态，无需重跑 GPU。', flush=True)
    atomic_json(out/'github_delivery.json', status)
    mirror(out, checkpoint)
    # Include the delivery receipt/warning in the final Drive ZIP too.
    results_zip(out, archive)
    shutil.copy2(archive, drive_archive)
    return status


def run(mode, part, run_id, source, repo, drive_root, token, shape_count=4, seed_count=20, publish=True):
    import torch
    drive_root = Path(drive_root)
    gpu = 'G4' if torch.cuda.get_device_capability()[0] >= 12 else 'A100'
    name = f'{run_id}_{mode}_{part}_{gpu}_{source[:12]}'
    out = Path('/content/t10-results')/name
    checkpoint = drive_root/'checkpoints'/name
    if checkpoint.exists():
        mirror(checkpoint, out)
    out.mkdir(parents=True, exist_ok=True)
    libs = [part] if mode == 'ablation' else ['liger', 'unsloth', 'vllm_ssd']
    baseline_root = Path('/content/t10-baselines')
    prepare_baselines(drive_root/'baselines', baseline_root, libs)
    start = time.monotonic()
    code = None
    try:
        # Calibrate each fresh Colab runtime; checkpoint contains provenance only.
        with open(out/'step0.log', 'w') as log:
            cal = subprocess.run([sys.executable, '-m', 'experiments.step0', '--out', str(out)],
                                 stdout=log, stderr=subprocess.STDOUT, timeout=300)
        if cal.returncode:
            raise RuntimeError('GPU calibration failed: see step0.log/step0.md; do not continue')
        import re
        text = (out/'step0.md').read_text()
        match = re.search(r'\*\*acc_mode for tl.dot: (.*?)\*\*', text)
        if not match:
            raise RuntimeError('Calibration did not record an accumulator mode')
        mode_value = 'rn' if match.group(1) == 'rn' else ast.literal_eval(match.group(1))
        command = [sys.executable, '-m', 'experiments.t10.campaign', '--mode', mode, '--part', part,
                   '--run-id', run_id,
                   '--out', str(out), '--baseline-root', str(baseline_root), '--budget-min', '270',
                   '--shape-count', str(shape_count), '--seed-count', str(seed_count),
                   '--acc-mode', json.dumps(mode_value)]
        with open(out/'campaign.log', 'a') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            last_sync, last_progress = 0., 0.
            while process.poll() is None:
                now = time.monotonic()
                if now-last_sync >= 300:
                    mirror(out, checkpoint)
                    last_sync = now
                    print('Drive checkpoint saved;', round((now-start)/60, 1), 'minutes', flush=True)
                if now-last_progress >= 60 and (out/'meta.json').exists():
                    m = json.loads((out/'meta.json').read_text())
                    print('Progress', m['completed'], '/', m['planned'], m['status'], flush=True)
                    last_progress = now
                if now-start > 280*60:
                    process.terminate()
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait()
                    raise TimeoutError('PART reached hard wall-time cap; completed checkpoints preserved')
                time.sleep(2)
            code = process.returncode
    finally:
        deliver_results(out, checkpoint, drive_root, name, repo, source, token, publish)
    if code != 0:
        raise RuntimeError(f'Campaign exit={code}; inspect STOP or budget checkpoint in results ZIP. Do not alter bounds.')
    return out
