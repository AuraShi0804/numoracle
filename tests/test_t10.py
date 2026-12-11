"""T10 contracts: unchanged default verdicts, delta, input domains and durable resume."""
import ast
import csv
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from numoracle import shadow as no
ck = importlib.import_module("numoracle.check")
from experiments.t10.checks import SETTINGS, Setting, check_outputs, build_refs
from experiments.t10.campaign import TINY, plan
from experiments.t10.storage import Journal, mirror
from experiments.t10.stress import shifted_inputs, finite_exact, sample
from experiments import liger_subjects as L, unsloth_subjects as U, vllm_ssd_subjects as V


def test_naive_off_by_default_and_only_splits_groups():
    assert no.CFG['ablate_naive_independence'] is False
    t = torch.ones(1, dtype=torch.float64)
    comps = [no.Comp(t,t,t,t,orig={1}), no.Comp(t,t,t,t,orig={1,2}), no.Comp(t,t,t,t,orig={3})]
    assert sorted(map(len, no._groups(comps))) == [1,2]
    with no.options(ablate_naive_independence=True):
        assert list(map(len, no._groups(comps))) == [1,1,1]
    assert no.CFG['ablate_naive_independence'] is False


@pytest.mark.parametrize('row', list(csv.DictReader(open(Path(__file__).parent/'fixtures/t10_cpu_verdicts.csv'))))
def test_full_matches_stored_source_52e744ea_cpu_verdicts(row):
    from tests.unsloth_emulations import emulate
    inputs = U.make_inputs(row['op'], json.loads(row['shape']), row['dtype'], int(row['seed']), 'gauss', 'cpu')
    refs, outputs = U.REFS[row['op']](inputs), emulate(row['op'], inputs)
    if row['kind'] == 'injected_fault':
        outputs[next(iter(outputs))].flatten()[0] += 100
    report = check_outputs(outputs, refs, SETTINGS[0])
    assert report['status'] == 'ok'
    assert report['verdict'] == row['verdict']


@pytest.mark.parametrize('delta', [1e-3,1e-6,1e-9,1e-12])
def test_delta_reaches_both_checks_and_whole_output_N(monkeypatch, delta):
    ck = importlib.import_module('numoracle.check')
    a = no.cast(no.shadow(torch.tensor([1.1,2.2])), 'bf16')
    b = no.cast(no.shadow(torch.tensor([3.3])), 'fp32')
    seen = []
    for name in ('check_max','check_rounded'):
        original = getattr(ck,name)
        def wrapper(*args, _name=name, _original=original, **kwargs):
            seen.append((_name,kwargs['delta'],kwargs['_N']))
            return _original(*args,**kwargs)
        monkeypatch.setattr(ck,name,wrapper)
    outputs = {'a': no.fm.rn(a.v,'bf16'), 'b': no.fm.rn(b.v,'fp32')}
    report = check_outputs(outputs,{'a':a,'b':b},Setting('test',delta=delta))
    assert report['verdict']=='pass'
    assert seen == [('check_max',delta,3),('check_rounded',delta,3)]*2


def test_small_delta_is_unsupported_and_no_finite_bound_is_not_pass():
    s = no.shadow(torch.ones(2)); s.m_int = 10**9
    assert check_outputs({'x':s.v},{'x':s},Setting('tiny',delta=1e-12))['status']=='unsupported_at_delta'
    s = no.shadow(torch.ones(2)); s.no_finite_bound=True
    rep = check_outputs({'x':s.v},{'x':s},SETTINGS[0])
    # Uncertified (A3) is inconclusive, as in the public check_kernel: neither a pass nor a detection.
    assert rep['status']=='no_finite_bound' and rep['verdict']=='inconclusive'
    assert rep['verdict'] == ck.check_kernel({'x': (s.v, s)})['verdict']


def test_t10_verdict_matches_check_kernel_three_states():
    """fail > inconclusive > pass, identical to the public check_kernel on the same outputs."""
    ok = no.shadow(torch.ones(3))
    bad = no.shadow(torch.ones(3))
    unc = no.shadow(torch.ones(3)); unc.no_finite_bound = True
    cases = [({'a': (ok.v, ok)}, 'pass'),
             ({'a': (ok.v, ok), 'u': (unc.v, unc)}, 'inconclusive'),
             ({'b': (bad.v + 1.0, bad), 'u': (unc.v, unc)}, 'fail')]
    for outs, expected in cases:
        rep = check_outputs({k: o for k, (o, _) in outs.items()}, {k: s for k, (_, s) in outs.items()}, SETTINGS[0])
        assert rep['verdict'] == expected == ck.check_kernel(outs)['verdict']
        assert rep['status'] == ('no_finite_bound' if expected == 'inconclusive' else 'ok')


def _cpu_subject(library):
    if library == 'vllm_ssd':
        # Aligned tiny sequences do not need the upstream layout helper.
        def ci(cu,cs,total):
            return torch.arange(total//cs,dtype=torch.int32), torch.zeros(total//cs,dtype=torch.int32)
        return SimpleNamespace(name=library,ops=['ssd','ssd_varlen'],
            make_inputs=lambda op,shape,dt,seed,kind,device: V.make_inputs(op,shape,dt,seed,kind,device,ci),
            numoracle_ref=V.ref_ssd)
    module = L if library == 'liger' else U
    return SimpleNamespace(name=library, ops=list(L.SHAPES) if library=='liger' else U.OPS,
        make_inputs=module.make_inputs, numoracle_ref=module.numoracle_ref if library=='liger' else lambda op,inp:U.REFS[op](inp))


@pytest.mark.parametrize('library', ['liger','unsloth','vllm_ssd'])
@pytest.mark.parametrize('dtype', ['bf16','fp16','fp32'])
@pytest.mark.parametrize('family', ['S1','S2','S3','S4'])
def test_every_stress_generator_has_finite_exact_outputs(library,dtype,family):
    subj=_cpu_subject(library)
    for op in subj.ops:
        inputs,refs,notes=shifted_inputs(subj,op,TINY[op],dtype,0,family,'cpu')
        assert finite_exact(refs),(library,op,dtype,family)
        assert notes['shifted']
        assert all(torch.isfinite(v).all() for v in inputs.values() if torch.is_tensor(v) and v.is_floating_point())


def test_each_construction_is_built_once():
    calls=[]
    subj=SimpleNamespace(numoracle_ref=lambda *_: calls.append(dict(no.CFG)) or {'x':no.shadow(torch.ones(1))})
    refs=build_refs(subj,'x',{})
    assert len(calls)==5
    assert refs['full'] is refs['A-noround'] is refs['delta-1e-12']


def test_resume_rejects_manifest_changes_and_skips_only_completed_cases(tmp_path):
    j=Journal(tmp_path/'a',{'source':'a','cases':[1]}); case={'seed':1}
    assert not j.done(case)
    j.commit(case,[{'verdict':'pass'}],{'full::x':np.ones(3)}, {})
    mirror(tmp_path/'a',tmp_path/'drive')
    restored=Journal(tmp_path/'drive',{'source':'a','cases':[1]})
    assert restored.done(case)
    assert list(restored.records())[0]['rows']==[{'verdict':'pass'}]
    with pytest.raises(ValueError,match='differs'):
        Journal(tmp_path/'drive',{'source':'b','cases':[1]})


def test_exact_element_median_not_median_of_output_medians(tmp_path):
    from experiments.t10.report import exact_median
    a,b=tmp_path/'a.npz',tmp_path/'b.npz'
    np.savez(a,**{'A::x':np.array([1.,2.,3.])});np.savez(b,**{'A::x':np.array([100.])})
    assert exact_median([a,b],'A')==(2.5,4)


def test_frozen_policy_uses_archived_worst_subset_operating_point(tmp_path,monkeypatch):
    from experiments.t10 import baseline as b
    from experiments.t10.report import write_csv
    monkeypatch.setitem(b.PAPER_KILLS,'fixture',7)
    rows=[]
    for policy,kills,fa in [('fair-grid/output/r0.01/s2',7,.005),('fair-grid/output/r0.1/s1',9,.3)]:
        for subset in ('main','heldout','degen'):
            rows.append(dict(policy=policy,reference='exact',subset=subset,fa_rate=fa,
                mutants_killed=kills,correct_unscored=0,safety_factor=2 if kills==7 else 1))
    write_csv(tmp_path/'t4_tolerance_sweep.csv',rows)
    write_csv(tmp_path/'t4_tuning_frontier.csv',[
        dict(reference='exact',subject='op',dtype='fp32',config='default',output='Y',base_rtol=.01,atol=.0001)])
    policies=b.freeze_policies(SimpleNamespace(root=tmp_path,library='fixture'))
    assert len(policies)==1 and policies[0]['main_kills']==7
    assert policies[0]['parameters'][0]['atol']==.0002
    assert policies[0]['parameters'][0]['rtol']==.02
    s=no.shadow(torch.tensor([1.],dtype=torch.float64))
    flags,audit=b.policy_flags(policies,dict(subject='op',dtype='fp32',config='default'),
        {'Y':torch.tensor([2.])},{'Y':torch.tensor([1.])},{'Y':s},with_audit=True)
    assert flags[policies[0]['name']] is True and audit[policies[0]['name']][0]['rtol']==.02
