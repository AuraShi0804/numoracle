"""Audit tolerance-only detections from one stored Liger ZIP, without rerunning kernels.

CSV input is filtered in pandas chunks. Large NPY members are streamed, retaining
only the candidate mutants and the correct runs needed to fit/pair their checks.
No oracle formula, tolerance, or archived result is modified.
"""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.tolerance_frontier import fit_tune, tolerance_flags, select


ORACLES = ['library', 'assert_close', 'atol=rtol=1e-2', 'aiter', 'numoracle', 'numoracle-stat']
INSTANCE = ['phase', 'subject', 'dtype', 'shape', 'seed', 'data', 'config']
RUN_COLUMNS = ['run_id', *INSTANCE, 'variant', 'kind', 'status', *ORACLES,
               'nm_ratio', 'nm_Z', 'nm_output', 'identical', 'base_flags']


def filtered_csv(archive, name, predicate, usecols=None):
    parts = []
    with archive.open(name) as stream:
        for chunk in pd.read_csv(stream, usecols=usecols, chunksize=4096,
                                 dtype={'base_flags': str} if name == 'runs.csv' else None):
            parts.append(chunk.loc[predicate(chunk)].copy())
    return pd.concat(parts, ignore_index=True)


def selected_array(archive, name, mask):
    """Stream a C-order numeric NPY member; do not load the entire large array."""
    with archive.open(name + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                  else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = reader(stream)
        if fortran or dtype.hasobject or shape[0] != len(mask):
            raise ValueError('Unexpected statistics schema')
        width = int(np.prod(shape[1:]))
        result = np.empty((int(mask.sum()), *shape[1:]), dtype=dtype)
        dest = 0
        for start in range(0, shape[0], 1024):
            count = min(1024, shape[0] - start)
            block = np.frombuffer(stream.read(count * width * dtype.itemsize), dtype=dtype)
            block = block.reshape(count, *shape[1:])[mask[start:start + count]]
            result[dest:dest + len(block)] = block
            dest += len(block)
    return result


def pair_runs(runs):
    bases = runs.loc[runs.kind.eq('correct')]
    if bases.duplicated(INSTANCE).any():
        raise ValueError('Duplicate correct run for an instance')
    paired = runs.loc[runs.kind.eq('mutant')].merge(
        bases, on=INSTANCE, suffixes=('', '_base'), validate='many_to_one', how='left', indicator=True)
    if not paired['_merge'].eq('both').all():
        raise ValueError('Candidate mutant without its correct counterpart')
    return paired.drop(columns='_merge')


def saved_flags(runs, oracle):
    return {int(r.run_id): (None if r.status != 'ok' or pd.isna(getattr(r, 'flag'))
                           else bool(r.flag))
            for r in runs[['run_id', 'status', oracle]].rename(columns={oracle: 'flag'}).itertuples()}


def paired_kills(paired, flags):
    return (paired.status.eq('ok') & paired.status_base.eq('ok') & paired.identical.eq(0)
            & paired.run_id.map(flags).eq(True) & paired.run_id_base.map(flags).eq(False))


def audit(path, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read('meta.json'))
        pairs = filtered_csv(z, 't4_mutant_pairs.csv',
                             lambda c: c.tolerance_killed.eq(1) & c.numoracle_killed.eq(0))
        sweep = pd.read_csv(z.open('t4_tolerance_sweep.csv'))
        pairs = pairs.merge(sweep, on=['policy', 'reference', 'subset'], validate='many_to_one')
        candidates = set(map(tuple, pairs[['subject', 'mutant']].drop_duplicates().to_numpy()))

        # Independently discover fixed-baseline candidates from the saved correct-run flags.
        def fixed_only(c):
            bf = c.base_flags.fillna('').str.zfill(len(ORACLES))
            eligible = c.phase.eq('main') & c.kind.eq('mutant') & c.status.eq('ok') & c.identical.eq(0)
            has_kill = pd.Series(False, index=c.index)
            for j, oracle in enumerate(ORACLES[:4]):
                has_kill |= c[oracle].eq(1) & bf.str[j].eq('0')
            return eligible & has_kill
        fixed_hits = filtered_csv(z, 'runs.csv', fixed_only, RUN_COLUMNS)
        # A mutant is 'only tolerance' only if certified numoracle never kills it in main.
        nm_hits = filtered_csv(z, 'runs.csv', lambda c: c.phase.eq('main') & c.kind.eq('mutant')
                              & c.status.eq('ok') & c.numoracle.eq(1)
                              & c.base_flags.fillna('').str.zfill(len(ORACLES)).str[4].eq('0'), RUN_COLUMNS)
        nm_keys = set(map(tuple, nm_hits[['subject', 'variant']].drop_duplicates().to_numpy()))
        fixed_keys = set(map(tuple, fixed_hits[['subject', 'variant']].drop_duplicates().to_numpy())) - nm_keys
        candidates |= fixed_keys
        ops = {op for op, _ in candidates}
        def target(c):
            mutant = pd.MultiIndex.from_frame(c[['subject', 'variant']]).isin(candidates)
            return mutant | (c.kind.eq('correct') & c.subject.isin(ops))
        runs = filtered_csv(z, 'runs.csv', target, RUN_COLUMNS)
        if runs.run_id.duplicated().any():
            raise ValueError('Duplicate run_id')
        paired = pair_runs(runs)
        outputs = filtered_csv(z, 'outputs.csv', lambda c: c.run_id.isin(runs.run_id))
        compression = {'method': 'gzip', 'mtime': 0}
        outputs.to_csv(out / 'candidate_outputs.csv.gz', index=False, compression=compression)
        runs.to_csv(out / 'candidate_runs.csv.gz', index=False, compression=compression)

        # The two flags are checked directly against each correct counterpart.
        counts = []
        for keys, group in paired.groupby(['phase', 'subject', 'variant', 'dtype', 'config']):
            row = dict(zip(['phase', 'subject', 'mutant', 'dtype', 'config'], keys))
            row.update(runs=len(group), changed=int(group.identical.eq(0).sum()),
                       certified_max_ratio=group.nm_ratio.max())
            for oracle in ORACLES:
                row[oracle + '_kills'] = int(paired_kills(group, saved_flags(runs, oracle)).sum())
                row[oracle + '_base_fa'] = int(group[oracle + '_base'].eq(1).sum())
            counts.append(row)
        pd.DataFrame(counts).to_csv(out / 'candidate_counts.csv', index=False)

        with tempfile.TemporaryDirectory(prefix='tolerance-audit-') as tmp:
            npz = Path(tmp) / 'stats.npz'
            with z.open('tolstats_outputs.npz') as src, npz.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            with np.load(npz, allow_pickle=False) as a:
                mask = np.isin(a['run_id'], runs.run_id)
                stats = {k: a[k][mask] for k in ['run_id', 'output', 'shape']}
                stats.update({k: a[k] for k in ['grid', 'refs']})
            with zipfile.ZipFile(npz) as a:
                stats.update({k: selected_array(a, k, mask) for k in ['f', 'c', 'index']})
            assert stats['grid'][0] == 0

        records = {r['run_id']: r for r in runs.to_dict('records')}
        output_lookup = outputs.set_index(['run_id', 'output'])
        stats_lookup = {(int(rid), str(name)): i for i, (rid, name) in
                        enumerate(zip(stats['run_id'], stats['output']))}
        witnesses, validated = [], []
        representatives = pairs.loc[pairs['subset'].eq('main')].sort_values(
            ['correct_fa', 'equivalent_fa', 'policy']).groupby(['reference', 'subject', 'mutant']).head(1)
        representative_keys = set(map(tuple, representatives[
            ['policy', 'reference', 'subset', 'subject', 'mutant']].to_numpy()))
        for (policy, ref), claims in pairs.groupby(['policy', 'reference']):
            j = list(stats['refs']).index(ref)
            factor = int(policy.rsplit('/s', 1)[1])
            diagonal = policy.startswith('fair-diag/')
            per_output = '/output/' in policy
            gi = None
            if not diagonal:
                declared = float(policy.split('/r', 1)[1].split('/', 1)[0])
                base = stats['grid'][np.argmin(abs(stats['grid'] - declared))]
                gi = int(np.searchsorted(stats['grid'], base))
            fitted = fit_tune(records, stats, j, diagonal=diagonal, per_output=per_output, grid_index=gi)
            if not diagonal:
                gi = int(np.searchsorted(stats['grid'], base * factor))
                assert stats['grid'][gi] == base * factor
            flags, worst = tolerance_flags(records, stats, fitted, j, factor, diagonal=diagonal,
                                           per_output=per_output, grid_index=gi)
            kills = paired_kills(paired, flags)
            for claim in claims.to_dict('records'):
                subset_mask = paired.run_id.map(lambda rid: select(records[rid], claim['subset'], meta))
                eligible = paired.subject.eq(claim['subject']) & paired.variant.eq(claim['mutant']) & subset_mask
                hits = paired.loc[eligible & kills]
                nm = paired_kills(paired.loc[eligible], saved_flags(runs, 'numoracle'))
                if hits.empty or nm.any():
                    raise AssertionError(f'Saved tolerance-only claim does not reproduce: {claim}')
                claim['reproduced_kill_runs'] = len(hits)
                validated.append(claim)
                key = tuple(claim[k] for k in ['policy', 'reference', 'subset', 'subject', 'mutant'])
                if key not in representative_keys:
                    continue
                hit = max(hits.to_dict('records'), key=lambda r: worst[r['run_id']][0])
                rid, bid = hit['run_id'], hit['run_id_base']
                excess, si = worst[rid]
                name = str(stats['output'][si])
                bi = stats_lookup[(bid, name)]
                group_key = (hit['subject'], hit['dtype'], hit['config'], name if per_output else '*')
                atol = fitted[group_key] * factor
                rtol = atol if diagonal else float(stats['grid'][gi])
                diag = output_lookup.loc[(rid, name)]
                baseline_diag = output_lookup.loc[(bid, name)]
                shape = tuple(int(x) for x in str(stats['shape'][si]).split('x') if x)
                flat = int(stats['index'][si, j, -1 if diagonal else gi])
                index = tuple(int(x) for x in np.unravel_index(flat, shape)) if shape else ()
                witness = {k: claim[k] for k in ['policy', 'reference', 'subset', 'subject', 'mutant',
                           'correct_fa', 'correct_n', 'equivalent_fa', 'equivalent_n', 'mutants_killed']}
                witness.update({k: hit[k] for k in INSTANCE if k not in witness})
                witness.update(run_id=rid, correct_run_id=bid, output=name, tolerance_worst_index=index,
                               atol=atol, rtol=rtol,
                               qualifying_kill_runs=len(hits), correct_max_score=worst[bid][0],
                               mutant_max_score=excess, score_kind='c - fitted_c' if diagonal else 'f(rtol) - atol',
                               mutant_abs_error=float(stats['f'][si, j, 0]),
                               correct_abs_error=float(stats['f'][bi, j, 0]),
                               mutant_cert_ratio=diag['ratio'], correct_cert_ratio=baseline_diag['ratio'],
                               mutant_cert=diag['cert'], mutant_rounded=diag['rounded'],
                               mutant_stat=diag['stat'], neff=diag['neff'])
                witnesses.append(witness)
        pd.DataFrame(validated).to_csv(out / 'profile_pairs.csv.gz', index=False, compression=compression)
        pd.DataFrame(witnesses).to_csv(out / 'profile_witnesses.csv', index=False)

        ce = paired.loc[paired.subject.eq('cross_entropy') & paired.variant.eq('M2#1') & paired.identical.eq(0)]
        loss_rows = []
        for row in ce.to_dict('records'):
            rid, bid = row['run_id'], row['run_id_base']
            row = {k: row[k] for k in ['run_id', 'run_id_base', *INSTANCE]}
            for label, run_id in [('mutant', rid), ('correct', bid)]:
                i = stats_lookup[(run_id, 'loss')]
                diag = output_lookup.loc[(run_id, 'loss')]
                row.update({label + '_' + k: diag[k] for k in ['ratio', 'cert', 'rounded', 'stat', 'neff', 'Z']})
                for j, ref in enumerate(stats['refs']):
                    row[label + '_abs_error_' + ref] = stats['f'][i, j, 0]
                    row[label + '_c_' + ref] = stats['c'][i, j]
            loss_rows.append(row)
        pd.DataFrame(loss_rows).to_csv(out / 'ce_changed_losses.csv', index=False)
        info = {k: meta[k] for k in ['repo_commit', 'device', 'torch', 'triton', 'interpreter', 'done']}
        info.update(archive_name=Path(path).name, candidates=sorted(candidates),
                    fixed_baseline_only_candidates=sorted(fixed_keys), selected_runs=len(runs),
                    reproduced_profile_pairs=len(validated), same_instance_correct_gate=True)
        with open(path, 'rb') as source:
            info['archive_sha256'] = hashlib.file_digest(source, 'sha256').hexdigest()
        (out / 'provenance.txt').write_text(json.dumps(info, indent=2) + '\n')
        # Retain the original metadata and summaries as provenance, using tracked text files.
        for name in ['meta.json', 'session.json', 'T4_summary.md', 'T5_summary.md']:
            (out / ('source_' + name.replace('.json', '.txt'))).write_bytes(z.read(name))
    print(f'Validated {len(validated)} tolerance-only profile pairs for {len(candidates)} candidates.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    audit(args.archive, args.out)
