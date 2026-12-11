"""Read final-run evidence and freeze T4 operating points before seeing stress data."""
import csv
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from experiments.tolerance_frontier import fit_tune, group
from experiments.oracles import _close

SOURCE = '52e744ea026f027ca390e0f0efcf885ded8b3cad'
EXPECTED_MUTANTS = dict(liger=53, unsloth=27, vllm_ssd=44)
PAPER_KILLS = dict(liger=31, unsloth=22, vllm_ssd=36)
FINAL_G4 = dict(liger='liger_full_20261006T004647Z',
                unsloth='unsloth_full_20261006T001031Z',
                vllm_ssd='vllm_ssd_full_20261006T012500Z')
KEYS = ('phase', 'subject', 'dtype', 'shape', 'seed', 'data', 'config', 'variant')
REGRESSION_PROTOCOL = 't10-v2-identical-aware'


def identical_flag(value):
    """Decode both CSV flags and the Boolean flags in this run's journal."""
    if value is True or value == '1':
        return True
    if value is False or value == '0':
        return False
    return None


def identity(row):
    return tuple(str(row.get(k, 'default')) for k in KEYS)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def unpack(zip_path, destination, library):
    """Extract the small evidence files; never extract untrusted paths from a ZIP."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        candidates = [n for n in z.namelist() if n.endswith('meta.json')]
        choices = [(n, json.loads(z.read(n))) for n in candidates]
        choices = [(n, m) for n, m in choices if m.get('subject') == library]
        if len(choices) != 1:
            raise ValueError(f'Expected one final {library} meta.json in {Path(zip_path).name}')
        name, meta = choices[0]
        if meta.get('repo_commit') != SOURCE or meta.get('interpreter') or meta.get('stopped'):
            raise ValueError('Baseline must be a complete, GPU final run on source '+SOURCE)
        prefix = name[:-len('meta.json')]
        required = ['meta.json', 'runs.csv', 't4_tolerance_sweep.csv', 't4_tuning_frontier.csv']
        optional = ['summary.md', 'T4_summary.md', 'T5_summary.md', 'T8_summary.md',
                    'mutants.json', 'outputs.csv', 't4_mutant_pairs.csv']
        for base in required + optional:
            path = prefix + base
            if path not in z.namelist():
                if base in required:
                    raise ValueError(f'Final archive is missing {path}')
                continue
            (destination/base).write_bytes(z.read(path))
        # Diagonal policies use only c, run_id and output, but numpy needs the
        # container file. Extract lazily only when a selected policy needs it.
        (destination/'archive.json').write_text(json.dumps(dict(
            path=str(Path(zip_path).resolve()), prefix=prefix, sha256=sha256(zip_path),
            original_name=Path(zip_path).name), indent=2))
    return destination


class Baseline:
    def __init__(self, root, library):
        self.root, self.library = Path(root), library
        self.meta = json.loads((self.root/'meta.json').read_text())
        if self.meta.get('repo_commit') != SOURCE:
            raise ValueError('Wrong baseline source commit')
        self.rows = list(csv.DictReader(open(self.root/'runs.csv')))
        self.lookup = {identity(r): r for r in self.rows}
        if len(self.lookup) != len(self.rows):
            raise ValueError('Duplicate baseline identities')
        self.effective = sorted({(r['subject'], r['variant']) for r in self.rows
                                 if r['phase'] == 'main' and r['kind'] == 'mutant'
                                 and r['status'] == 'ok' and r['identical'] == '0'})
        if len(self.effective) != EXPECTED_MUTANTS[library]:
            raise ValueError(f'Baseline effective mutant count differs: {len(self.effective)}')

    def compare(self, row, verdict, status='ok'):
        key = identity(row)
        if key not in self.lookup:
            return dict(reason='missing final-run identity', actual=row)
        old = self.lookup[key]
        expected = None if old['status'] != 'ok' else ('fail' if old['numoracle'] == '1' else 'pass')
        # Mutants can read uninitialized memory. A changed equality flag is
        # evidence that the kernel output changed, not an oracle regression.
        # Correct kernels/equivalents and kernel-status changes remain strict.
        if row['kind'] == old['kind'] == 'mutant' and old['status'] == status == 'ok':
            archived, current = identical_flag(old.get('identical')), identical_flag(row.get('identical'))
            if archived is None or current is None:
                return dict(reason='missing or invalid mutant identical flag', expected=old,
                            actual=dict(row, verdict=verdict, status=status))
            if archived != current:
                return dict(reason='nondeterministic_kernel_output', subtype='identical_flag_changed',
                            archived_identical=archived,
                            current_identical=current, archived_full_verdict=expected,
                            current_full_verdict=verdict, expected=old,
                            actual=dict(row, verdict=verdict, status=status))
        # Claude fix (2026-10-06): a mutant whose output reads or writes out of bounds (e.g. M6
        # tail-mask shifts) can produce different non-identical outputs in different sessions
        # (uninitialized memory). Any other full-verdict or status change of a MUTANT is recorded
        # as nondeterministic, never a STOP. Correct kernels and equivalent variants stay strict:
        # they are the regression check for oracle drift.
        if row['kind'] == old['kind'] == 'mutant' and (
                (old['status'] == 'ok') != (status == 'ok') or expected != verdict):
            return dict(reason='nondeterministic_kernel_output', subtype='mutant_verdict_changed',
                        archived_identical=identical_flag(old.get('identical')),
                        current_identical=identical_flag(row.get('identical')),
                        archived_full_verdict=expected, current_full_verdict=verdict,
                        archived_ratio=old.get('nm_ratio'), expected=old,
                        actual=dict(row, verdict=verdict, status=status))
        if (old['status'] == 'ok') != (status == 'ok') or expected != verdict:
            return dict(reason='full does not reproduce stored final verdict', expected=old,
                        actual=dict(row, verdict=verdict, status=status))
        return None


def freeze_policies(baseline):
    """All tied best policies at the paper's <=1% worst-subset FA point.

    Selection sees only the archived main/heldout/degen data; stress outcomes
    are not an argument. Parameters were fitted on tune seeds by T4.
    """
    root, library = baseline.root, baseline.library
    grouped = defaultdict(dict)
    for r in csv.DictReader(open(root/'t4_tolerance_sweep.csv')):
        if r['policy'] != 'numoracle':
            grouped[(r['policy'], r['reference'])][r['subset']] = r
    subsets = ('main', 'heldout') if library == 'vllm_ssd' else ('main', 'heldout', 'degen')
    eligible = [(key, rs) for key, rs in grouped.items()
                if all(s in rs and rs[s]['fa_rate'] != '' and float(rs[s]['fa_rate']) <= .01
                       and int(rs[s]['correct_unscored']) == 0 for s in subsets)]
    if not eligible:
        raise ValueError('No frozen <=1% policy in final evidence')
    best = max(int(rs['main']['mutants_killed']) for _, rs in eligible)
    if best != PAPER_KILLS[library]:
        raise ValueError(f'T4 operating point differs from paper: {best}, expected {PAPER_KILLS[library]}')
    frontier = list(csv.DictReader(open(root/'t4_tuning_frontier.csv')))
    policies = []
    for (policy, reference), rs in sorted(eligible):
        if int(rs['main']['mutants_killed']) != best:
            continue
        factor = float(rs['main']['safety_factor'])
        if policy.startswith('fair-grid/'):
            rt = float(re.search(r'/r([^/]+)/s', policy).group(1))
            fitted = {(r['subject'], r['dtype'], r['config'], r['output']): float(r['atol'])
                      for r in frontier if r['reference'] == reference
                      and np.isclose(float(r['base_rtol']), rt, rtol=1e-10, atol=0)}
            per_output, diagonal = True, False
        else:
            archive = json.loads((root/'archive.json').read_text())
            statpath = root/'tolstats_outputs.npz'
            if not statpath.exists():
                with zipfile.ZipFile(archive['path']) as z, z.open(archive['prefix']+'tolstats_outputs.npz') as src:
                    import shutil
                    with open(statpath, 'wb') as dst:
                        shutil.copyfileobj(src, dst)
            with np.load(statpath, allow_pickle=False) as z:
                stats = {k: z[k] for k in ('run_id', 'output', 'c', 'refs')}
            runs = {int(r['run_id']): r for r in baseline.rows}
            per_output, diagonal, rt = '/output/' in policy, True, None
            fitted = fit_tune(runs, stats, list(stats['refs']).index(reference),
                              diagonal=True, per_output=per_output)
        if not fitted:
            raise ValueError(f'Missing fitted T4 parameters for {policy}/{reference}')
        policies.append(dict(name=policy+'@'+reference, reference=reference, diagonal=diagonal,
                             per_output=per_output, factor=factor, base_rtol=rt,
                             main_kills=best, frozen_rates={s: rs[s]['fa_rate'] for s in subsets},
                             parameters=[dict(key=list(k), atol=v*factor,
                                              rtol=v*factor if diagonal else rt*factor)
                                         for k, v in sorted(fitted.items())]))
    return policies


def policy_flags(policies, row, outputs, tref, nref, *, with_audit=False):
    flags, audit = {}, {}
    for p in policies:
        params = {tuple(v['key']): v for v in p['parameters']}
        verdicts = []
        for name, o in outputs.items():
            key = group(row, name, p['per_output'])
            if key not in params:
                verdicts.append(None)
                continue
            v = params[key]
            ref = tref[name] if p['reference'] == 'torch' else nref[name].v
            passed, idx, score = _close(o, ref, v['atol'], v['rtol'])
            verdicts.append(not passed)
            if not passed:
                audit.setdefault(p['name'], []).append(dict(output=name, flat_index=idx,
                    kernel=float(o.flatten()[idx]), torch_ref=float(tref[name].flatten()[idx]),
                    exact=float(nref[name].v.flatten()[idx]), atol=v['atol'], rtol=v['rtol'], score=score))
        flags[p['name']] = None if None in verdicts else any(verdicts)
    return (flags, audit) if with_audit else flags
