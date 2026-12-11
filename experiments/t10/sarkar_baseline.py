"""Offline baseline: operator-aware percentile calibration (Sarkar 2026, arXiv:2607.16228).

For each (op, dtype[, output]) the tolerance is 1.5 x the 95th percentile of max|o - r| over passing correct-kernel
runs; a run is flagged if any output's max|o - r| exceeds its tolerance. Computed from the stored per-output
statistics of the final runs (tolstats_outputs.npz: f(t=0) = max_i |o_i - r_i|), with no GPU re-run.

Calibration sets:
  fair      - the tune phase (10 Gaussian seeds, first shape), as a developer would calibrate before release;
  hindsight - all correct main runs (the evaluation inputs themselves), an optimistic ceiling.
Granularity: per (op, dtype, output) [default, favourable to the baseline] or per (op, dtype) as in the paper.
References: the PyTorch reference in the kernel dtype ('torch') and the exact float64 value ('exact').

python -m experiments.t10.sarkar_baseline --run liger=<dir> --run unsloth=<dir> --run vllm_ssd=<dir> --out <dir>
Each <dir> contains runs.csv, meta.json and tolstats_outputs.npz of one final campaign.
Sanity check: the numoracle kill count recomputed with the same kill definition must equal the paper's.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PCT, FACTOR = 95, 1.5


def load(d):
    d = Path(d)
    runs = {int(r['run_id']): r for r in csv.DictReader(open(d / 'runs.csv'))}
    meta = json.load(open(d / 'meta.json'))
    z = np.load(d / 'tolstats_outputs.npz', allow_pickle=False)
    refs = list(z['refs'])
    assert z['grid'][0] == 0.0
    maxabs = defaultdict(dict)          # run_id -> output -> (torch, exact)
    for rid, out, f in zip(z['run_id'], z['output'], z['f']):
        maxabs[int(rid)][str(out)] = f[:, 0]
    return runs, meta, refs, maxabs


def instance(r):
    return (r['subject'], r['dtype'], r['shape'], r['seed'], r['data'], r['phase'], r['config'])


def subsets(r, meta):
    first = {op: labels[0] for op, labels in meta['shape_labels'].items()}
    out = []
    if r['phase'] == 'main':
        out.append('main')
        if r['data'] != 'gauss' and r['shape'] != first.get(r['subject']):
            out.append('heldout')
    elif r['phase'] == 'degen':
        out.append('degen')
    return out


def tolerances(runs, maxabs, cal, gran, ref):
    vals = defaultdict(list)
    for rid, r in runs.items():
        if r['kind'] != 'correct' or r['status'] != 'ok' or rid not in maxabs:
            continue
        if (cal == 'fair' and r['phase'] != 'tune') or (cal == 'hindsight' and r['phase'] != 'main'):
            continue
        for out, v in maxabs[rid].items():
            if np.isfinite(v[ref]):
                vals[(r['subject'], r['dtype'], out if gran == 'output' else '*')].append(v[ref])
    return {k: FACTOR * float(np.percentile(v, PCT)) for k, v in vals.items()}


def flagged(r, rid, maxabs, tol, gran, ref):
    if r['status'] != 'ok' or rid not in maxabs:
        return None
    for out, v in maxabs[rid].items():
        t = tol.get((r['subject'], r['dtype'], out if gran == 'output' else '*'))
        if t is None:
            return None
        if not np.isfinite(v[ref]) or v[ref] > t:
            return True
    return False


def evaluate(lib, d):
    runs, meta, refs, maxabs = load(d)
    correct_at = {instance(r): rid for rid, r in runs.items() if r['kind'] == 'correct'}
    rows = []
    # Effective mutants: some ok run that is not bit-identical to the correct kernel (paper definition).
    eff = defaultdict(set)
    for rid, r in runs.items():
        if r['kind'] == 'mutant' and r['status'] == 'ok' and r['identical'] in ('0', 'False', 'false'):
            for s in subsets(r, meta):
                eff[s].add((r['subject'], r['variant']))

    def kills(flag_fn):
        k = defaultdict(set)
        for rid, r in runs.items():
            if r['kind'] != 'mutant':
                continue
            crid = correct_at.get(instance(r))
            if crid is None or flag_fn(r, rid) is not True or flag_fn(runs[crid], crid) is not False:
                continue
            for s in subsets(r, meta):
                if (r['subject'], r['variant']) in eff[s]:
                    k[s].add((r['subject'], r['variant']))
        return k

    def fas(flag_fn, kind):
        fa, n = defaultdict(int), defaultdict(int)
        for rid, r in runs.items():
            if r['kind'] != kind:
                continue
            f = flag_fn(r, rid)
            if f is None:
                continue
            for s in subsets(r, meta):
                n[s] += 1; fa[s] += int(f)
        return fa, n

    # Sanity check with the archived numoracle column.
    nm = lambda r, rid: None if r['status'] != 'ok' else r['numoracle'] == '1'
    k_nm = kills(nm)
    rows.append(dict(library=lib, method='numoracle (archived)', calibration='-', granularity='-', reference='exact',
                     **summary(fas(nm, 'correct'), fas(nm, 'equivalent'), k_nm, eff)))
    for cal in ('fair', 'hindsight'):
        for gran in ('output', 'op'):
            for j, ref in enumerate(refs):
                tol = tolerances(runs, maxabs, cal, gran, j)
                fn = lambda r, rid, tol=tol, gran=gran, j=j: flagged(r, rid, maxabs, tol, gran, j)
                rows.append(dict(library=lib, method='p95x1.5', calibration=cal, granularity=gran, reference=ref,
                                 **summary(fas(fn, 'correct'), fas(fn, 'equivalent'), kills(fn), eff)))
    return rows


def summary(fa_c, fa_v, k, eff):
    out = {}
    for s in ('main', 'heldout', 'degen'):
        out[f'{s}_correct_fa'] = f'{fa_c[0][s]}/{fa_c[1][s]}'
        out[f'{s}_variant_fa'] = f'{fa_v[0][s]}/{fa_v[1][s]}'
        out[f'{s}_kills'] = f'{len(k[s])}/{len(eff[s])}'
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', required=True, help='library=dir')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in a.run:
        lib, d = spec.split('=', 1)
        rows += evaluate(lib, d)
        print('[sarkar]', lib, 'done', flush=True)
    with open(out / 'sarkar_baseline.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
