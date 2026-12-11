"""Paired A4/A5 bounds and tightness with identical locally and globally seeded inputs."""
import argparse
import csv
import hashlib
import statistics
from collections import defaultdict
from pathlib import Path

import torch
from tests import acceptance as A


def _digest(v, variants):
    h = hashlib.sha256()
    for t in [v] + [tensor for kind, output, _ in variants.values() if kind == 'correct'
                    for tensor in (output if isinstance(output, tuple) else (output,))]:
        h.update(str((tuple(t.shape), t.dtype)).encode())
        h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _ratios(S, variants):
    ratios = []
    B = S.bound()
    for kind, output, _ in variants.values():
        if kind != 'correct':
            continue
        if isinstance(output, tuple):
            output = output[0].double() * output[1].double()
        ratios.append(float(((output.double() - S.v).abs() / B).max()))
    return ratios


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--capture')
    mode.add_argument('--baseline')
    p.add_argument('--trials', type=int, default=20)
    p.add_argument('--out', default='results/A5_bound_comparison.md')
    args = p.parse_args()
    old = {} if args.capture else torch.load(args.baseline, weights_only=True)
    new, records = {}, []
    grouped = defaultdict(list)
    for builder in A.BUILDERS:
        for t in range(args.trials):
            seed, kind = 10000 + 97*t, A.KINDS[t % len(A.KINDS)]
            # The t3 Chi2 sampler uses the global RNG; the builder seed alone is insufficient.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                cases = builder(seed, kind)
            for op, S, variants in cases:
                if isinstance(S, dict):
                    S = S['deq']
                B = S.bound()
                item = dict(B=B.clone(), digest=_digest(S.v, variants), ratios=_ratios(S, variants))
                if args.capture:
                    new[(op, t)] = item
                    continue
                before = old[(op, t)]
                assert item['digest'] == before['digest'], (op, t, 'unpaired inputs/outputs')
                prior = before['B']
                assert bool((torch.isfinite(B) & torch.isfinite(prior) & (B > 0) & (prior > 0)).all())
                row = dict(op=op, trial=t, data=kind, value_output_sha256=item['digest'],
                           median_old_new=float((prior / B).median()), median_new_old=float((B / prior).median()),
                           old_tightness=statistics.median(before['ratios']),
                           new_tightness=statistics.median(item['ratios']))
                records.append(row)
                grouped[op].append((row, before['ratios'], item['ratios']))
        print(builder.__name__, flush=True)
    if args.capture:
        torch.save(new, args.capture)
        return
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix('.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=records[0], lineterminator='\n'); w.writeheader(); w.writerows(records)
    lines = ['# A5 revised bound and tightness comparison', '',
             'Baseline: ce11ffa8ca2203082755c2da74bb3abff704c29a (Addendum 4 rules plus the 8N lambda fix).',
             f'{args.trials} paired trials/op, seed 10000+97*t; gauss/t3/outlier/cancel; unchanged acceptance shapes.',
             'Both local and global Torch RNGs are seeded per trial; every mathematical value and correct output is SHA-256 checked for equality.',
             'B columns use mathematical bounds, before the separate B_impl allowance. Bounds are median over elements, then median over trials.',
             'Tightness is median max(|o-v|/B) over all correct variants and trials; rmsnorm_fp8_quant uses the dequantized output.',
             'This A5 comparison is not the final T7 paper table.', '',
             '| op | median old/new B | median new/old B | old tightness | new tightness | B growth >10% |',
             '|---|---:|---:|---:|---:|---|']
    for op, rr in grouped.items():
        oldnew = statistics.median(r[0]['median_old_new'] for r in rr)
        newold = statistics.median(r[0]['median_new_old'] for r in rr)
        oldratio = statistics.median(x for r in rr for x in r[1])
        newratio = statistics.median(x for r in rr for x in r[2])
        lines.append(f'| {op} | {oldnew:.9g} | {newold:.9g} | {oldratio:.9g} | {newratio:.9g} | {"FLAG" if newold > 1.1 else "no"} |')
    lines += ['', f'Raw per-trial measurements: `{out.with_suffix(".csv").name}`.',
              'Reproduce: copy this script into the pinned baseline checkout, run --capture /tmp/a4.pt, then run --baseline /tmp/a4.pt under the revised A5 source.']
    out.write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
