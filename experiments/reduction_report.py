"""T5 loss-only mutant outcomes, always separated by reduction and oracle layer."""
import csv
from pathlib import Path

from experiments.oracles import ORACLES

TARGETS = ('M2#0', 'M2#1', 'M4#0')


def write_reduction_report(out, data):
    if data.meta['subject'] != 'liger' or 'cross_entropy' not in data.meta['ops']:
        return
    rows = []
    for config in data.meta.get('configurations', {}).get('cross_entropy', ['mean']):
        for name in TARGETS:
            rs = [r for r in data.runs if r['subject'] == 'cross_entropy' and r['variant'] == name
                  and r['phase'] == 'main' and r.get('config', 'mean') == config]
            for oracle in ORACLES:
                good = [r for r in rs if r['status'] == 'ok' and data.base(r) is not None and
                        data.flag(oracle, r['run_id']) is not None and data.flag(oracle, data.base(r)['run_id']) is False]
                hits = [r for r in good if data.flag(oracle, r['run_id'])]
                loss_hits = [r for r in hits if
                             (data.outputs[r['run_id']].get('loss', {}).get('cert') == '0' if oracle == 'numoracle' else
                              data.outputs[r['run_id']].get('loss', {}).get('stat') == 'fail' if oracle == 'numoracle-stat' else False)]
                rows.append(dict(reduction=config, mutant=name, oracle=oracle, killed=bool(hits) if good else '',
                                 eligible_runs=len(good), flagged_runs=len(hits), loss_flagged_runs=len(loss_hits),
                                 crashes=sum(r['status'] != 'ok' for r in rs),
                                 status='observed' if good else 'not evaluated'))
    path = Path(out)
    with open(path / 't5_loss_mutants.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    lines = ['已同时记录 cross_entropy 的 mean 与 none 配置。',
             'none 保留逐行 loss；其梯度对应逐行上游梯度均为 1。',
             '三个 loss-only mutant 按 reduction 与 oracle 分开报告。',
             '标记为未评估的项目不计作漏检，崩溃另列。',
             '统计层不跨运行合并；详细数据见 t5_loss_mutants.csv。', '',
             '# T5: cross_entropy reduction=none', '',
             'The first none shape has 128 independent rows; the remaining shapes retain the historical row counts.',
             'Mutant IDs and sources are unchanged. The same-instance correct run must pass for a kill to count.',
             'A target not present in quick mode is not evaluated, rather than reported as missed.', '',
             '| reduction | mutant | oracle | killed | eligible | crashes |', '|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['reduction']} | {r['mutant']} | {r['oracle']} | {r['killed'] if r['eligible_runs'] else 'not evaluated'} | {r['eligible_runs']} | {r['crashes']} |")
    (path / 'T5_summary.md').write_text('\n'.join(lines) + '\n')
