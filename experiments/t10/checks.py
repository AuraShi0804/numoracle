"""Experiment settings and certified checks, using the unchanged public checks.

The whole-call N/M budget and both verdicts match check_kernel. Statistical
diagnostics are intentionally not re-evaluated for each mutant/configuration.
"""
import math
from dataclasses import dataclass, field

import torch
import importlib
ck = importlib.import_module('numoracle.check')
from numoracle.shadow import CFG, options, p_not_G


@dataclass(frozen=True)
class Setting:
    name: str
    flags: dict = field(default_factory=dict)
    delta: float = 1e-6
    rounded: bool = True
    sound: bool = True


SETTINGS = (
    Setting('full'), Setting('A-noq', {'quadrature': False}),
    Setting('A-noord', {'ordered_products': False}),
    Setting('A-worst', {'fixed_inputs': True}), Setting('A-noround', rounded=False),
    Setting('A-naive', {'ablate_naive_independence': True}, sound=False),
    Setting('delta-1e-3', delta=1e-3), Setting('delta-1e-9', delta=1e-9),
    Setting('delta-1e-12', delta=1e-12),
)
DEFAULT_FLAGS = dict(ordered_products=True, quadrature=True, fixed_inputs=False,
                     ablate_naive_independence=False)


def context(setting):
    return options(**dict(DEFAULT_FLAGS, **setting.flags))


def build_refs(subject, op, inputs, settings=SETTINGS):
    """One Shadow construction for each distinct construction configuration."""
    cache, result = {}, {}
    for setting in settings:
        key = tuple(sorted(setting.flags.items()))
        if key not in cache:
            with context(setting):
                cache[key] = subject.numoracle_ref(op, inputs)
        result[setting.name] = cache[key]
    return result


def check_outputs(outputs, refs, setting):
    N = sum(s.numel() for s in refs.values())
    M = sum(s.m_int for s in refs.values())
    with context(setting):
        if p_not_G(M) > setting.delta / 2:
            return dict(status='unsupported_at_delta', verdict=None, N=N, M=M,
                        delta=setting.delta, reason=f'M_int={M}; lam_i={CFG["lam_i"]}')
        reports, bounds = {}, {}
        for name, s in refs.items():
            cm = ck.check_max(outputs[name], s, delta=setting.delta, _N=N)
            checks = [cm]
            if setting.rounded and s.pre is not None and s.fmt is not None:
                checks.append(ck.check_rounded(outputs[name], s, delta=setting.delta, _N=N))
            reports[name] = checks
            bounds[name] = ck.certified_bound(s, delta=setting.delta, N=N)
        # Same three-state rule as check_kernel: fail if any certified element fails, otherwise inconclusive if
        # any element is uncertified (A3: no finite bound), otherwise pass. Inconclusive is neither a pass nor a
        # detection; such rows keep status 'no_finite_bound' and are excluded from false alarms and kills.
        verdict = ck._combine_cert(c['verdict'] for cs in reports.values() for c in cs)
        uncertified = sum(c['details'].get('n_uncertified', 0) for cs in reports.values() for c in cs)
        ratio = max(c[0]['details']['max_ratio'] for c in reports.values())
    return dict(status='no_finite_bound' if verdict == 'inconclusive' else 'ok',
                verdict=verdict, ratio=ratio, n_uncertified=uncertified,
                N=N, M=M, delta=setting.delta, reports=reports, bounds=bounds)


def write_witness(root, row, inputs, outputs, refs, setting, report):
    """A-naive and fail-closed states are never labelled sound counterexamples."""
    import json
    from pathlib import Path
    root = Path(root)
    failures = []
    with context(setting):
        for name, checks in report['reports'].items():
            if all(c['verdict'] == 'pass' for c in checks):
                continue
            s, o, B = refs[name], outputs[name].double(), report['bounds'][name]
            bad = next((c for c in checks if c['verdict'] == 'fail'), None) or next(c for c in checks if c['verdict'] != 'pass')
            d = bad['details']
            witness = (d.get('failures') or d.get('disallowed') or d.get('worst'))[0]
            idx = tuple(witness['index'])
            components = [dict(axes=sorted(key), origins=sorted(c.orig),
                               **{f: float(getattr(c, f).expand(s.shape)[idx])
                                  for f in ('P', 'Vu', 'Vw', 'W')}) for key, c in s.comps.items()]
            failures.append(dict(output=name, index=idx, kernel=float(o[idx]), exact=float(s.v[idx]),
                                 bound=float(B[idx]), D=float(s.D[idx]), components=components, checks=checks))
    payload = dict(instance=row, setting=setting.name, delta=setting.delta,
                   N=report['N'], M=report['M'], failures=failures)
    (root/'COUNTEREXAMPLE_3.md').write_text(
        '# T10: STOP — correct kernel or behaviour-preserving variant rejected\n\n'
        'No numerical formula was changed. This is a witness pending reviewer diagnosis.\n'
        'Re-run the recorded instance with the pinned source and inputs in COUNTEREXAMPLE_3.pt.\n\n'
        '```json\n'+json.dumps(payload, indent=2)+'\n```\n')
    cpu = lambda d: {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in d.items()}
    torch.save(dict(inputs=cpu(inputs), outputs=cpu(outputs), evidence=payload), root/'COUNTEREXAMPLE_3.pt')
