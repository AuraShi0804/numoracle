"""Post-hoc, offline re-evaluation of the stored native FP8 GEMM outputs (no GPU).

The supplemental G4 run (results/supplemental/G4/mechanisms, original notebook) checked native torch._scaled_mm
outputs against the accuracy-mode reference only. Accuracy mode bounds the distance to the product of the
*unquantized* operands, so the FP8 quantization error (u_e4m3 = 2^-4) dominates the bound; it checks the kernel as
a whole, quantization included. Parity mode (the reference used by the earlier E2 experiment) takes the stored FP8
codes and scales as exact inputs, so its bound covers only accumulation and scaling; it checks the GEMM given its
quantized operands. This script recomputes both from the stored inputs, codes, scales and GPU outputs. Parity mode
is an analysis added after the run, not part of the preregistered notebook, and does not replace the accuracy-mode
result.

    python -m experiments.supplemental.fp8_offline_reeval [--raw DIR] [--out CSV]
"""
import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path

import torch

no = importlib.import_module('numoracle.shadow')
ck = importlib.import_module('numoracle.check')
refs = importlib.import_module('numoracle.refs')
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'results/supplemental/G4/mechanisms/raw'
ACC_MODE = ('rz', 16)   # Step 0 on the RTX PRO 6000 (results/supplemental/G4/step0.md), as used by the run
DELTA = 1e-6


def digest(t):
    t = t.detach().cpu().contiguous()
    head = json.dumps({'dtype': str(t.dtype), 'shape': list(t.shape)}, sort_keys=True).encode()
    return hashlib.sha256(head + t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=str(RAW))
    ap.add_argument('--out', default=str(ROOT / 'results/supplemental/G4/mechanisms/fp8_offline_reeval.csv'))
    a = ap.parse_args(argv)
    rows = []
    for path in sorted(Path(a.raw).glob('fp8_*.pt')):
        d = torch.load(path, weights_only=False)
        for k, v in d['outputs'].items():      # the stored outputs are the ones the run checked
            assert digest(v) == d['output_sha256'][k], (path, k)
        A, W = d['inputs']['A'], d['inputs']['W']
        A8, W8, sa, sb = (d['auxiliary'][k] for k in ('A8', 'W8', 'sa', 'sb'))
        with no.options(acc_mode=ACC_MODE):
            acc = refs.scaled_gemm_fp8(no.shadow(A), no.shadow(W), 'tensor', quantize=True, out='fp32')
            par = refs.scaled_gemm_fp8(no.shadow(A8.double() * sa.double()), no.shadow(W8.double() * sb.double()),
                                       'tensor', quantize=False, out='fp32')
            verdicts = {}
            for mode, S in (('accuracy', acc), ('parity', par)):
                for variant, o in d['outputs'].items():
                    rep = ck.check_kernel({'Y': (o.double(), S)}, delta=DELTA)
                    ratio = rep['outputs']['Y']['ratio']
                    verdicts[mode, variant] = rep['verdict']
                    rows.append(dict(case_id=d['case']['case_id'], reference_mode=mode, variant=variant,
                                     verdict=rep['verdict'], max_error_over_bound=ratio,
                                     output_sha256=d['output_sha256'][variant]))
        for mode in ('accuracy', 'parity'):
            fault = [v for (m, v) in verdicts if m == mode and v != 'correct'][0]
            rows.append(dict(case_id=d['case']['case_id'], reference_mode=mode, variant='paired_detection',
                             verdict=verdicts[mode, 'correct'] == 'pass' and verdicts[mode, fault] == 'fail'))
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['case_id', 'reference_mode', 'variant', 'verdict', 'max_error_over_bound',
                                          'output_sha256'])
        w.writeheader()
        w.writerows(rows)
    for mode in ('accuracy', 'parity'):
        ok = sum(r['verdict'] == 'pass' for r in rows if r['reference_mode'] == mode and r['variant'] == 'correct')
        det = sum(r['verdict'] is True for r in rows if r['reference_mode'] == mode and r['variant'] == 'paired_detection')
        n = sum(r['variant'] == 'correct' and r['reference_mode'] == mode for r in rows)
        print(f'{mode:8s} correct pass {ok}/{n}  paired detections {det}/{n}')


if __name__ == '__main__':
    main()
