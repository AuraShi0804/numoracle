"""A5 integration: whole-call budgets, per-output diagnostics, and fp32 interval witnesses."""
import json
import math

import pytest
import torch

from experiments import oracles
from experiments.counterexample import save_witness
from numoracle import shadow as no
from numoracle.check import certified_bound, check, check_max


def _random_shadow(n):
    # A synthetic sum of many private rounding events: W > lambda R so N matters.
    p = torch.full((n,), 1e-6, dtype=torch.float64)
    c = no.Comp(p, p/3, p, 32*p.sqrt(), orig={no.new_id()})
    return no.Shadow(torch.zeros(n, dtype=torch.float64), comps={frozenset(): c}, m_int=32*n)


def test_evaluate_uses_one_joint_budget_and_preserves_output_diagnostics(monkeypatch):
    refs = dict(loss=_random_shadow(1), grad=_random_shadow(128))
    total = 129
    single = certified_bound(refs['loss'])
    joint = certified_bound(refs['loss'], N=total)
    outputs = dict(loss=(single+joint)/2, grad=refs['grad'].v.clone())
    tref = {k: s.v for k, s in refs.items()}
    assert check_max(outputs['loss'], refs['loss'])['verdict'] == 'fail'
    real = oracles.check_kernel
    calls = []

    def capture(pairs):
        r = real(pairs)
        calls.append((set(pairs), r))
        return r

    monkeypatch.setattr(oracles, 'check_kernel', capture)
    flags, details = oracles.evaluate('fp32', 32, outputs, tref, refs, {})
    assert len(calls) == 1 and calls[0][0] == set(outputs)
    assert flags['numoracle'] is False and flags['library'] is None
    for name, d in details.items():
        report = calls[0][1]['outputs'][name]
        nm = d['_nm']
        assert nm['N_tot'] == total and nm['kernel_M_int'] == 32*total
        assert nm['lam'] == math.sqrt(2*math.log(8*total/no.DELTA))
        assert nm['ratio'] == report['ratio'] and nm['Z'] == report['Z']
        assert nm['B'] == float(certified_bound(refs[name], N=total).flatten()[d['numoracle'][1]])
        assert d['numoracle'][2] == pytest.approx(nm['ratio'])
    assert details['loss']['_nm']['bias'] == pytest.approx(0.)  # sign(v)=0
    assert details['loss']['_nm']['stat'] == 'inconclusive'
    assert details['loss']['_nm']['neff'] == 1 and details['grad']['_nm']['neff'] == 128
    # The later output must be able to fail the complete call while loss still passes.
    outputs['grad'][37] = 2*certified_bound(refs['grad'], N=total)[37]
    flags, details = oracles.evaluate('fp32', 32, outputs, tref, refs, {})
    assert len(calls) == 2  # exactly one call per evaluate
    assert flags['numoracle'] and details['loss']['numoracle'][0]
    assert not details['grad']['numoracle'][0] and details['grad']['numoracle'][1] == 37


def test_evaluate_enforces_whole_kernel_intermediate_budget():
    refs = dict(a=no.shadow(torch.zeros(1)), b=no.shadow(torch.zeros(2)))
    limit = no.DELTA/(4*math.exp(-no.CFG['lam_i']**2/2))
    for s in refs.values():
        s.m_int = int(.75*limit)
        assert check_max(s.v, s)['verdict'] == 'pass'
    outputs = {k: s.v for k, s in refs.items()}
    with pytest.raises(AssertionError, match='whole-kernel'):
        oracles.evaluate('fp32', 1, outputs, outputs, refs, {})


def test_fp32_interval_only_failure_survives_evaluation_and_witness(tmp_path):
    # Inside B_impl but outside the final RN interval: old standalone check() missed this fp32 check.
    x = torch.tensor([1+2.**-24+2.**-39], dtype=torch.float64)
    refs = dict(loss=no.cast(no.shadow(x), 'fp32'), grad=no.shadow(torch.zeros(128)))
    outputs = dict(loss=torch.ones(1), grad=torch.zeros(128))
    assert check(outputs['loss'], refs['loss'])['certified']['verdict'] == 'pass'
    flags, details = oracles.evaluate('fp32', 1, outputs, outputs, refs, {})
    assert flags['numoracle'] and not details['loss']['numoracle'][0]
    assert details['loss']['_nm']['ratio'] < 1 and details['loss']['_nm']['rounded'] == 0
    stem = save_witness(tmp_path, dict(subject='synthetic_fp32_interval'), {}, outputs, refs)
    saved = torch.load(tmp_path/f'{stem}.pt', weights_only=True)
    report = json.loads((tmp_path/f'{stem}.md').read_text().split('```json\n')[1].split('```')[0])
    assert saved['kernel_budget']['N_tot'] == report['kernel_budget']['N_tot'] == 129
    assert set(saved['outputs']) == {'loss'} and len(report['failures']) == 1
    assert torch.equal(saved['outputs']['loss']['B'], certified_bound(refs['loss'], N=129))
    checks = report['failures'][0]['checks']['details']['checks']
    assert [(c['check'], c['verdict']) for c in checks] == [('check_max', 'pass'), ('check_rounded', 'fail')]
