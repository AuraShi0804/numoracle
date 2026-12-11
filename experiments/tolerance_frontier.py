"""T4: CPU-only, tune-only per-output tolerance frontiers and mutant-level comparisons.

For every fixed rtol, fit each output's smallest ATOL_GRID value passing all tune runs.
Keep every such point (never choose using evaluation/mutant outcomes), then scale BOTH
coordinates by 1/2/4/8/16. Different outputs have separate fitted atols. Campaign policies
share the base rtol index; this is a declared sweep, not a combinatorial global optimum.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.output_stats import ATOL_GRID, FAIR_RTOL_GRID, SAFETY_FACTORS
from experiments.stats import mcnemar_exact


def writer(path, fields):
    f = open(path, 'w', newline='')
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    return f, w


def group(row, output, per_output=True):
    return (row['subject'], row['dtype'], row.get('config', 'default'), output if per_output else '*')


def fit_tune(runs, stats, ref, *, diagonal=False, per_output=True, grid_index=None):
    """No access to main/equivalent/mutant outcomes when selecting tolerance parameters."""
    groups = defaultdict(list)
    for i, rid in enumerate(stats['run_id']):
        r = runs[int(rid)]
        if r['phase'] == 'tune' and r['kind'] == 'correct' and r['status'] == 'ok':
            val = stats['c'][i, ref] if diagonal else stats['f'][i, ref, grid_index]
            groups[group(r, str(stats['output'][i]), per_output)].append(float(val))
    fitted = {}
    for key, values in groups.items():
        if not np.isfinite(values).all():
            continue
        need = max(0.0, max(values))
        if diagonal:
            fitted[key] = need
        else:
            pos = int(np.searchsorted(ATOL_GRID, need))
            if pos < len(ATOL_GRID):
                fitted[key] = float(ATOL_GRID[pos])
    return fitted


def tolerance_flags(runs, stats, fitted, ref, factor, *, diagonal=False, per_output=True, grid_index=None):
    """Run verdict is the OR over outputs; missing fit/statistics stay unscored (None)."""
    flags, worst = {}, {}
    for i, rid0 in enumerate(stats['run_id']):
        rid = int(rid0)
        r = runs[rid]
        key = group(r, str(stats['output'][i]), per_output)
        if key not in fitted or r['status'] != 'ok':
            flags[rid] = None
            continue
        value = stats['c'][i, ref] if diagonal else stats['f'][i, ref, grid_index]
        if np.isnan(value):
            flags[rid] = None
            continue
        score = float(value - factor * fitted[key])
        if rid not in flags:
            flags[rid] = False
        if flags[rid] is not None:
            flags[rid] = flags[rid] or score > 0
        if rid not in worst or score > worst[rid][0]:
            worst[rid] = (score, i)
    return flags, worst


def instance(r):
    return tuple(r.get(k, 'default') for k in ('phase', 'subject', 'dtype', 'shape', 'seed', 'data', 'config'))


def select(r, subset, meta):
    if subset == 'heldout':
        configured = meta.get('configured_shapes', {}).get(r['subject'], {}).get(r.get('config', 'default'))
        shape = ('x'.join(map(str, configured[0])) if configured else
                 meta.get('shape_labels', {}).get(r['subject'], [''])[0])
        return r['phase'] == 'main' and r['data'] != 'gauss' and r['shape'] != shape
    return r['phase'] == subset


def outcomes(runs, flags, subset, meta):
    selected = [r for r in runs.values() if r['status'] == 'ok' and select(r, subset, meta)]
    bases = {instance(r): r for r in selected if r['kind'] == 'correct'}
    pairs, observable = {}, set()
    for r in selected:
        if r['kind'] != 'mutant':
            continue
        key = (r['subject'], r['variant'])
        b = bases.get(instance(r))
        if b is None or r.get('identical', '') == '':
            continue
        if r['identical'] == '0':
            observable.add(key)
        fv, fb = flags.get(r['run_id']), flags.get(b['run_id'])
        if fv is not None and fb is not None:
            pairs[key] = pairs.get(key, False) or (fv and not fb)
    pairs = {k: v for k, v in pairs.items() if k in observable}
    rates = {}
    for kind in ('correct', 'equivalent'):
        rs = [r for r in selected if r['kind'] == kind]
        vals = [flags.get(r['run_id']) for r in rs]
        known = [v for v in vals if v is not None]
        rates[kind] = (sum(known), len(known), len(vals) - len(known))
    return rates, pairs


def write_frontier(out):
    out = Path(out)
    if not (out / 'tolstats_outputs.npz').exists():
        return None
    with np.load(out / 'tolstats_outputs.npz', allow_pickle=False) as z:
        stats = {k: z[k] for k in z.files}
    if len(stats['run_id']) == 0:
        return None
    runs = {int(r['run_id']): dict(r, run_id=int(r['run_id'])) for r in csv.DictReader(open(out / 'runs.csv'))}
    meta = json.loads((out / 'meta.json').read_text())
    nm = {i: bool(int(r['numoracle'])) if r['status'] == 'ok' and r.get('numoracle', '') != '' else None
          for i, r in runs.items()}
    witnesses = {int(si): j for j, si in enumerate(stats['audit_row'])}
    sweep = []
    ff, fw = writer(out / 't4_tuning_frontier.csv',
                    ['reference', 'subject', 'dtype', 'config', 'output', 'base_rtol', 'atol', 'grid_status'])
    af, aw = writer(out / 't4_audit.csv',
                    ['policy', 'reference', 'run_id', 'phase', 'subject', 'dtype', 'shape', 'seed', 'data', 'config',
                     'variant', 'output', 'index', 'kernel', 'torch_ref', 'exact', 'bound', 'atol', 'rtol', 'score'])
    pf, pw = writer(out / 't4_mutant_pairs.csv',
                    ['policy', 'reference', 'subset', 'subject', 'mutant', 'tolerance_killed', 'numoracle_killed'])

    def record(policy, ref, factor, flags, worst=None, fitted=None, diagonal=False, per_output=True, gi=None, rt=0):
        for subset in ('main', 'heldout', 'degen'):
            rates, pairs = outcomes(runs, flags, subset, meta)
            _, npairs = outcomes(runs, nm, subset, meta)
            common = sorted(pairs.keys() & npairs.keys())
            b = sum(npairs[k] and not pairs[k] for k in common)
            c = sum(pairs[k] and not npairs[k] for k in common)
            cf, cn, cm = rates['correct']
            ef, en, em = rates['equivalent']
            sweep.append(dict(policy=policy, reference=ref, safety_factor=factor, subset=subset,
                              correct_fa=cf, correct_n=cn, correct_unscored=cm, fa_rate=cf/cn if cn else '',
                              equivalent_fa=ef, equivalent_n=en, equivalent_unscored=em,
                              mutants_killed=sum(pairs.values()), mutants_n=len(pairs),
                              paired_mutants=len(common), only_numoracle=b, only_tolerance=c,
                              mcnemar_p=mcnemar_exact(b, c)))
            for key in common:
                pw.writerow(dict(policy=policy, reference=ref, subset=subset, subject=key[0], mutant=key[1],
                                 tolerance_killed=int(pairs[key]), numoracle_killed=int(npairs[key])))
        if worst is None:
            return
        j = list(stats['refs']).index(ref)
        wi = -1 if diagonal else gi
        for rid, flag in flags.items():
            r = runs[rid]
            if not flag or r['kind'] not in ('correct', 'equivalent'):
                continue
            score, si = worst[rid]
            if si not in witnesses:
                raise ValueError(f'missing audit witness for flagged run {rid}')
            name = str(stats['output'][si])
            values = stats['witness'][witnesses[si], j, wi]
            flat = int(stats['index'][si, j, wi])
            shape = tuple(int(x) for x in str(stats['shape'][si]).split('x') if x)
            index = tuple(int(x) for x in np.unravel_index(flat, shape)) if shape else ()
            a = factor * fitted[group(r, name, per_output)]
            aw.writerow(dict(policy=policy, reference=ref, run_id=rid, **{k: r.get(k, 'default') for k in
                              ('phase', 'subject', 'dtype', 'shape', 'seed', 'data', 'config', 'variant')},
                             output=name, index=index, kernel=values[0], torch_ref=values[1], exact=values[2],
                             bound=values[3], atol=a, rtol=a if diagonal else rt, score=score))

    record('numoracle', 'exact', 1, nm)
    try:
        for j, ref in enumerate(stats['refs']):
            for per_output in (False, True):
                fitted = fit_tune(runs, stats, j, diagonal=True, per_output=per_output)
                for factor in SAFETY_FACTORS:
                    flags, worst = tolerance_flags(runs, stats, fitted, j, factor, diagonal=True, per_output=per_output)
                    record(f'fair-diag/{"output" if per_output else "op"}/s{factor}', str(ref), factor, flags,
                           worst, fitted, True, per_output)
            for base_rt in FAIR_RTOL_GRID:
                gi = int(np.searchsorted(stats['grid'], base_rt))
                if gi == len(stats['grid']) or stats['grid'][gi] != base_rt:
                    raise ValueError('stored rtol grid does not contain the declared fair grid')
                fitted = fit_tune(runs, stats, j, grid_index=gi)
                for key, atol in sorted(fitted.items()):
                    fw.writerow(dict(reference=ref, subject=key[0], dtype=key[1], config=key[2], output=key[3],
                                     base_rtol=base_rt, atol=atol, grid_status='smallest tune-feasible atol'))
                for factor in SAFETY_FACTORS:
                    rt = float(base_rt * factor)
                    si = int(np.searchsorted(stats['grid'], rt))
                    if si == len(stats['grid']) or stats['grid'][si] != rt:
                        raise ValueError('stored grid missing a scaled rtol')
                    flags, worst = tolerance_flags(runs, stats, fitted, j, factor, grid_index=si)
                    record(f'fair-grid/output/r{base_rt:.12g}/s{factor}', str(ref), factor, flags, worst,
                           fitted, False, True, si, rt)
    finally:
        ff.close(); af.close(); pf.close()
    # Mark every non-dominated observed FA/detection point, without using it to select a deployed tolerance.
    for r in sweep:
        peers = [p for p in sweep if p['subset'] == r['subset'] and p['reference'] == r['reference']
                 and p['fa_rate'] != '' and p['mutants_n'] == r['mutants_n']
                 and p['correct_n'] == r['correct_n'] and p['correct_unscored'] == r['correct_unscored']]
        r['pareto'] = int(r['fa_rate'] != '' and not any(p['fa_rate'] <= r['fa_rate'] and
                         p['mutants_killed'] >= r['mutants_killed'] and
                         (p['fa_rate'] < r['fa_rate'] or p['mutants_killed'] > r['mutants_killed']) for p in peers))
    sf, sw = writer(out / 't4_tolerance_sweep.csv', list(sweep[0]))
    sw.writerows(sweep); sf.close()
    plot(sweep, out / 't4_false_alarm_vs_kills.png', interpreter=meta.get('interpreter', False))
    lines = ['已按每个输出分别拟合容差，并保留每个候选点。',
             '公平容差仅使用 tune 阶段的正确运行；评估数据不参与选点。',
             '安全系数同时乘 atol 和 rtol，覆盖 1、2、4、8、16。',
             '误报及最差元素见 t4_audit.csv；检测按 mutant 汇总。',
             '同一 seed 下的运行不独立，McNemar 仅作 mutant 层面的探索性比较。', '',
             '# T4: per-output fair tolerance baselines', '',
             'Source: runs.csv, meta.json, tolstats_outputs.npz in this directory. No runs are pooled across archives.',
             'The fixed 2-D grid is ATOL_GRID × FAIR_RTOL_GRID. For each output and each rtol, retain the smallest',
             'tune-feasible atol on that grid. All boundary points and their safety-factor variants are reported.',
             'Outputs fit separate atols; campaign profiles share the base rtol index. This is not the exponential',
             'cross-product of all output-specific rtol choices, nor a claim of a globally optimal tolerance.',
             'Diagonal baselines are reported both per op and per output; reduction configurations fit separately.',
             'Heldout means main runs with both a non-gaussian family and a shape different from the tuning shape.',
             'A kill requires a flagged mutant and a passing correct kernel on the same instance. Crashes and',
             'bit-identical mutants are excluded; missing fits remain unscored and appear in denominators.',
             'The figure shows correct-run false-alarm rate, with equivalent-run rates in the CSV. McNemar pairs',
             'mutant IDs, not individual runs. Shared seeds and related mutations limit inferential independence.', '',
             '![False alarms vs mutants killed](t4_false_alarm_vs_kills.png)', '',
             '## Numoracle points', '', '| subset | false alarms | effective mutants killed |', '|---|---|---|']
    for r in sweep:
        if r['policy'] == 'numoracle':
            lines.append(f"| {r['subset']} | {r['correct_fa']}/{r['correct_n']} | {r['mutants_killed']}/{r['mutants_n']} |")
    (out / 'T4_summary.md').write_text('\n'.join(lines) + '\n')
    return sweep


def write_legacy_audit(data):
    """Worst elements for every false alarm of the existing post/diag/fair tolerance oracles."""
    from experiments.report import TOL_ORACLES
    path = Path(data.out) / 'tolstats_outputs.npz'
    if not path.exists():
        return
    with np.load(path, allow_pickle=False) as z:
        s = {k: z[k] for k in z.files}
    audit = {int(si): j for j, si in enumerate(s['audit_row'])}
    outputs = defaultdict(list)
    for i, rid in enumerate(s['run_id']): outputs[int(rid)].append(i)
    f, w = writer(Path(data.out) / 't4_legacy_audit.csv',
                  ['oracle', 'run_id', 'phase', 'subject', 'dtype', 'shape', 'seed', 'data', 'config', 'variant',
                   'output', 'flat_index', 'kernel', 'torch_ref', 'exact', 'bound', 'atol', 'rtol', 'score'])
    try:
        for oracle in TOL_ORACLES:
            if oracle not in data.flags: continue
            label, ref = oracle.split('/')
            rule = label.split('-')[1]
            j = list(s['refs']).index(ref)
            for r in data.ok:
                rid = r['run_id']
                if r['kind'] not in ('correct', 'equivalent') or not data.flags[oracle].get(rid): continue
                if not outputs[rid]: continue  # --no-tol / partial rows are explicitly unscored
                choice = data.tol_choice[ref][rule][(r['subject'], r['dtype'])]
                if rule == 'post':
                    atol, old_gi = choice
                    rt = float(data.tol_choice[ref]['grid'][old_gi])
                    gi = int(np.searchsorted(s['grid'], rt))
                    si = max(outputs[rid], key=lambda i: s['f'][i, j, gi]-atol)
                    score = float(s['f'][si, j, gi]-atol)
                else:
                    atol = rt = float(choice)
                    gi = -1
                    si = max(outputs[rid], key=lambda i: s['c'][i, j]-atol)
                    score = float(s['c'][si, j]-atol)
                if si not in audit: raise ValueError(f'missing witness for {oracle} run {rid}')
                vals = s['witness'][audit[si], j, gi]
                w.writerow(dict(oracle=oracle, run_id=rid, **{k: r.get(k, 'default') for k in
                            ('phase', 'subject', 'dtype', 'shape', 'seed', 'data', 'config', 'variant')},
                            output=s['output'][si], flat_index=int(s['index'][si, j, gi]), kernel=vals[0],
                            torch_ref=vals[1], exact=vals[2], bound=vals[3], atol=atol, rtol=rt, score=score))
    finally:
        f.close()


def plot(rows, path, interpreter=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    if interpreter:
        fig.suptitle('CPU interpreter smoke check — not GPU evidence', fontsize=11)
    for ax, subset in zip(axes, ('main', 'heldout', 'degen')):
        for ref, color in [('torch', '#2365ad'), ('exact', '#df8836')]:
            rs = [r for r in rows if r['subset'] == subset and r['reference'] == ref and
                  r['policy'] != 'numoracle' and r['fa_rate'] != '']
            ax.scatter([100*r['fa_rate'] for r in rs], [r['mutants_killed'] for r in rs], s=10, alpha=.45,
                       color=color, label=f'tolerance vs {ref}')
        nr = next(r for r in rows if r['policy'] == 'numoracle' and r['subset'] == subset)
        if nr['fa_rate'] != '':
            ax.scatter([100*nr['fa_rate']], [nr['mutants_killed']], color='#a71930', marker='*', s=130, label='numoracle')
        else:
            ax.text(.5, .5, 'No evaluated correct runs', ha='center', va='center', transform=ax.transAxes)
        ax.set(title=subset, xlabel='Correct-run false alarms (%)', ylabel='Effective mutants killed')
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(-2, 102)
        ax.set_ylim(bottom=-.1)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if write_frontier(a.out) is None:
        raise SystemExit('No per-output statistics: run the new GPU notebook first; old maxima cannot be unmixed.')
