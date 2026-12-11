"""Rebuild T10 tables from atomic run records, without running a GPU kernel."""
import argparse
import csv
import gzip
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from experiments.t10.storage import atomic_json
from experiments.t10.baseline import identity


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields or ['status'])
        writer.writeheader(); writer.writerows(rows)


def exact_median(files, setting):
    """External-memory exact element median, with no element subsampling."""
    counts = []
    for file in files:
        with np.load(file, allow_pickle=False) as z:
            counts.append(sum(z[k].size for k in z.files if k.startswith(setting+'::')))
    n = sum(counts)
    if not n:
        return None, 0
    with tempfile.TemporaryDirectory() as tmp:
        a = np.memmap(Path(tmp)/'ratios.bin', dtype=np.float64, mode='w+', shape=(n,))
        offset = 0
        for file in files:
            with np.load(file, allow_pickle=False) as z:
                for k in z.files:
                    if k.startswith(setting+'::'):
                        x = z[k].ravel(); a[offset:offset+len(x)] = x; offset += len(x)
        a.partition([n//2] if n%2 else [n//2-1, n//2])
        value = float(a[n//2]) if n%2 else float(a[n//2-1]/2 + a[n//2]/2)
        del a
    return value, n


def summarize(root):
    root = Path(root)
    groups, ratio_files, adjustments, allrows = defaultdict(list), defaultdict(set), [], []
    universes, nondeterministic, events = defaultdict(set), defaultdict(set), {}
    for path in sorted((root/'cases').glob('*.json.gz')):
        with gzip.open(path, 'rt') as f:
            record = json.load(f)
        c = record['case']
        if record['adjustments']:
            adjustments.append(dict(case=c, **record['adjustments']))
        for r in record['rows']:
            allrows.append(r)
            event_id = (r['library'], *identity(r))
            changed = r.get('baseline_comparison') == 'nondeterministic_kernel_output'
            if changed:
                events[event_id] = r
            subsets = [r['data']] if r['phase'] == 'stress' else [r['phase']]+(['heldout'] if r['heldout'] else [])
            for subset in subsets:
                key = (r['library'], r['setting'], subset)
                groups[key].append(r)
                # All configurations see the same kernel outputs. Define the
                # effective universe once from this run, never from an archive
                # or from configuration-dependent supported/finite verdicts.
                if r['setting'] == 'full' and r['kind'] == 'mutant' and r.get('identical') is False:
                    universes[(r['library'], subset)].add((r['subject'], r['variant']))
                if changed:
                    nondeterministic[(r['library'], subset)].add(event_id)
                npz = path.with_name(path.name.removesuffix('.json.gz')+'.npz')
                if r['kind'] == 'correct' and npz.exists():
                    ratio_files[key].add(npz)
    atomic_json(root/'stress_adjustments.json', adjustments)
    # Compact JSONL CSVs keep raw audit evidence; large per-element ratios are
    # separate Drive checkpoints and are not needed to inspect per-run verdicts.
    flat = [{k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in allrows]
    write_csv(root/'runs.csv', flat)
    write_csv(root/'nondeterministic_kernel_outputs.csv', [
        {k: r.get(k) for k in ('library', 'phase', 'subject', 'dtype', 'shape', 'seed', 'data',
                              'config', 'variant', 'baseline_comparison', 'archived_identical',
                              'identical', 'archived_full_verdict', 'verdict')}
        for _, r in sorted(events.items())])
    summaries = []
    for (lib, setting, subset), rows in sorted(groups.items()):
        correct = [r for r in rows if r['kind'] == 'correct']
        equivalent = [r for r in rows if r['kind'] == 'equivalent']
        result = dict(library=lib, setting=setting, subset=subset)
        for kind, data in [('correct', correct), ('variant', equivalent)]:
            result.update({kind+'_n': len(data), kind+'_scored': sum(r['status'] == 'ok' for r in data),
                           kind+'_fa': sum(r['status'] == 'ok' and r['verdict'] == 'fail' for r in data),
                           kind+'_no_finite_bound': sum(r['status'] == 'no_finite_bound' for r in data),
                           kind+'_unsupported_delta': sum(r['status'] == 'unsupported_at_delta' for r in data),
                           kind+'_unscored': sum(r['status'] in ('unscored', 'crash') for r in data)})
        mutants = [r for r in rows if r['kind'] == 'mutant']
        covered = {(r['subject'], r['variant']) for r in mutants if r['status'] == 'ok' and r.get('identical') is False}
        universe = universes[(lib, subset)]
        kills = {(r['subject'], r['variant']) for r in mutants if r['status'] == 'ok' and r['verdict'] == 'fail'
                 and r.get('base_status') == 'ok' and r.get('base_verdict') == 'pass'}
        result.update(mutants_killed=len(kills & universe), mutants_n=len(universe), mutants_covered=len(covered & universe),
                      mutant_crash_runs=sum(r['status'] == 'crash' for r in mutants),
                      nondeterministic_kernel_output_count=len(nondeterministic[(lib, subset)]))
        ratios = [r['ratio'] for r in correct if r['status'] == 'ok' and r.get('ratio') is not None]
        result['ratio_median'] = float(np.median(ratios)) if ratios else None
        result['ratio_p99'] = float(np.quantile(ratios, .99)) if ratios else None
        result['bound_ratio_median'], result['bound_ratio_elements'] = exact_median(sorted(ratio_files[(lib, setting, subset)]), setting)
        summaries.append(result)
    write_csv(root/'metrics.csv', summaries)
    meta = json.loads((root/'meta.json').read_text()) if (root/'meta.json').exists() else {}
    meta['nondeterministic_kernel_output_count'] = len(events)
    meta['mutant_universe_source'] = 'current_run_kernel_outputs_shared_across_settings'
    atomic_json(root/'meta.json', meta)
    lines = ['T10 数据已按逐次运行记录重新汇总。',
             'A-naive 是故意不可靠的对照，误报不算理论反例。',
             '无有限界、δ 不支持与未评分均单列，不当作通过。',
             f'nondeterministic_kernel_output：{len(events)} 次；kills 与分母仅使用本次运行。',
             f'当前状态：{meta.get("status", "unknown")}；论文可用：{meta.get("paper_eligible", False)}。', '',
             '| library | setting | family | correct FA / scored | variants FA / scored | no finite bound | unsupported δ | kills / N | median ratio | p99 ratio | median B/B_full |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        values = [r['library'], r['setting'], r['subset'], f"{r['correct_fa']}/{r['correct_scored']}",
                  f"{r['variant_fa']}/{r['variant_scored']}", r['correct_no_finite_bound'],
                  r['correct_unsupported_delta'], f"{r['mutants_killed']}/{r['mutants_n']}",
                  r['ratio_median'], r['ratio_p99'], r['bound_ratio_median']]
        lines.append('| '+' | '.join('n/a' if x is None else str(x) for x in values)+' |')
    lines += ['', 'Source: [metrics.csv](metrics.csv), [runs.csv](runs.csv).',
              'Nondeterministic output events (one per mutant/input, not per oracle setting): '
              '[nondeterministic_kernel_outputs.csv](nondeterministic_kernel_outputs.csv).',
              'All settings share the current-run effective mutant universe within each subset. '
              'Archived verdicts and effective-mutant counts never enter kills or denominators.',
              'Held-out events are also main events; do not add subset/setting counts to get the total.',
              'All input-domain decisions: [stress_adjustments.json](stress_adjustments.json).',
              'The default δ=1e-6 row is `full`; held-out is a subset of main, not an extra experiment.',
              'A budget checkpoint is incomplete. Resume the same manifest; do not report it as a full campaign.']
    (root/'summary.md').write_text('\n'.join(lines)+'\n')
    (root/'T10_summary.md').write_text('\n'.join(lines)+'\n')
    return summaries


if __name__ == '__main__':
    ap = argparse.ArgumentParser(__doc__); ap.add_argument('--out', required=True)
    args = ap.parse_args(); summarize(args.out)
