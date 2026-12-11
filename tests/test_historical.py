"""Meaningful CPU tests for references, calibration, diagnostics and source integrity.

These do NOT execute CUDA kernels and must not be described as GPU results.
"""
import ast
import hashlib
import inspect
import json
import math
from pathlib import Path
import numpy as np
import pytest
import torch
import numoracle
import numoracle.shadow as no
from experiments.historical import subjects as sub,stats,runner,upstream
from experiments.historical.loaders import load_pair
from experiments.historical.sources import ensure_sources

ROOT=ensure_sources()


def spec(case,**kw):
    s=next(sub.plans(case,True))
    s['shape']=(3,8,19) if case=='liger1433' else (3,19)
    s.update(kw)
    return s


@pytest.mark.parametrize('case',runner.CASES)
@pytest.mark.parametrize('dtype',['bf16','fp16'])
def test_shadow_centers_match_independent_fp64(case,dtype):
    s=spec(case,dtype=dtype);inp=sub.inputs(s,'cpu')
    with no.options(fixed_inputs=False):S=sub.shadows(s,inp)
    truth=sub.refs(s,inp)
    assert set(S)==set(truth)
    for k,v in S.items():
        torch.testing.assert_close(v.v,truth[k],atol=5e-12,rtol=3e-12)
        assert bool((v.D>=0).all()) and bool((v.bound()>=0).all())


@pytest.mark.parametrize('case',['liger92','liger986'])
@pytest.mark.parametrize('dtype',['bf16','fp16'])
def test_parity_centers_match_explicit_rounding(case,dtype):
    s=spec(case,dtype=dtype);inp=sub.inputs(s,'cpu')
    with no.options(fixed_inputs=False):S=sub.shadows(s,inp,'parity')
    ref=sub.refs(s,inp,'parity')
    accuracy=sub.refs(s,inp,'accuracy')
    assert any(not torch.equal(ref[k],accuracy[k]) for k in ref)
    for k,v in S.items():torch.testing.assert_close(v.v,ref[k],rtol=3e-12,atol=5e-12)


@pytest.mark.parametrize('case',['liger92','unsloth10617'])
def test_gemma_reference_centers(case):
    s=spec(case,gemma=True);inp=sub.inputs(s,'cpu')
    with no.options(fixed_inputs=False):S=sub.shadows(s,inp,'parity' if case=='liger92' else 'accuracy')
    ref=sub.refs(s,inp,'parity' if case=='liger92' else 'accuracy')
    for k,v in S.items():torch.testing.assert_close(v.v,ref[k],rtol=3e-12,atol=5e-12)


@pytest.mark.parametrize('beta',[.5,1.])
def test_jsd_other_betas_match_fp64_autograd(beta):
    s=spec('liger1433',beta=beta);inp=sub.inputs(s,'cpu')
    with no.options(fixed_inputs=False):S=sub.shadows(s,inp)
    ref=sub.refs(s,inp)
    for k,v in S.items():torch.testing.assert_close(v.v,ref[k],rtol=3e-12,atol=5e-12)


def test_unsloth_chunked_ce_matches_fp64():
    s=spec('unsloth10616',shape=(3,65537));inp=sub.inputs(s,'cpu')
    with no.options(fixed_inputs=False):S=sub.shadows(s,inp)
    ref=sub.refs(s,inp)
    for k,v in S.items():torch.testing.assert_close(v.v,ref[k],rtol=1e-10,atol=1e-12)


@pytest.mark.parametrize('kind',['dy_columns','dy_rows','dy_expanded','x_columns','w_columns','w_expanded'])
def test_layout_copy_preserves_values_strides_and_physical_padding(kind):
    s=spec('unsloth10617',kind=kind);inp=sub.inputs(s,'cpu')
    for x in inp.values():
        y=sub.clone_layout(x)
        assert x.stride()==y.stride() and x.storage_offset()==y.storage_offset()
        assert x.untyped_storage().data_ptr()!=y.untyped_storage().data_ptr()
        n=x.untyped_storage().nbytes()//x.element_size()
        torch.testing.assert_close(torch.as_strided(x,(n,),(1,),storage_offset=0),
                                   torch.as_strided(y,(n,),(1,),storage_offset=0),rtol=0,atol=0)


def test_ce_diagnostic_uses_full_N_and_actual_bound_rule():
    s=spec('liger1329',dtype='fp16',kind='confident');inp=sub.inputs(s,'cpu')
    common=dict(case=s['case'],dtype=s['dtype'],kind=s['kind'],seed=s['seed'],version='before',pair_id='test',numoracle_certified=False)
    for fixed in (True,False):
        with no.options(fixed_inputs=fixed):S=sub.shadows(s,inp)['grad']
        # A deliberately displaced observed output gives nonzero diagnostic ratios.
        out={'grad':(S.v+1e-4).to(torch.float16)}
        rows=runner.ce_bounds(dict(**s,_target=inp['target']),dict(**common,fixed_inputs=fixed),out,S)
        final=[r for r in rows if r['layer']=='final']
        assert len(final)==3
        for row in final:
            assert row['N']==57 and row['lam']==no.lam_N(57)
            B=row['D']+(row['Wt'] if fixed else min(row['Wt'],row['lambda_R']))
            assert row['B_math']==pytest.approx(B)
            assert row['B']==pytest.approx((1+2.**-15)*B+2.**-40*abs(row['v']))
            assert row['error_over_B']==pytest.approx(row['abs_error']/row['B'])
        assert any(r['layer']=='pre_store' for r in rows)


def test_ce_both_assumptions_use_identical_inputs():
    s=spec('liger1329',dtype='fp16',kind='confident')
    a,b=sub.inputs(s,'cpu'),sub.inputs(s,'cpu')
    assert runner.input_hash(a)==runner.input_hash(b)
    assert set(runner.CASES).isdisjoint({'vllm21783'})


def test_ln_v1_stress_epsilon_is_preserved():
    assert sub.old.EPS_LN==1e-5
    from experiments import liger_subjects
    assert liger_subjects.EPS_LN==1e-6


def test_signature_equals_direct_allclose_and_gpu_path_on_cpu():
    out={'a':np.array([0.,.02,12.,-.001])};ref={'a':np.array([0.,0.,10.,.002])}
    a=stats.signature_numpy(out,ref)
    b=stats.signature({k:torch.tensor(v) for k,v in out.items()},{k:torch.tensor(v) for k,v in ref.items()})
    np.testing.assert_allclose(a['frontier'],b['frontier'],rtol=0,atol=0)
    assert a['tied']==b['tied']
    for i in (0,15,45,100,177):
        for atol in (0.,.001,.1,1.):
            p=dict(status='ok',index=i,atol=atol)
            assert stats.fails(a,p)==bool(np.any(np.abs(out['a']-ref['a'])>atol+stats.GRID[i]*np.abs(ref['a'])))


def test_grid_and_tied_are_zero_FA_on_their_correct_calibration():
    sig=[stats.signature_numpy({'x':np.array([1+e,1e-4+e/10])},{'x':np.array([1.,1e-4])}) for e in (.001,.003,.01)]
    for p in (stats.fit_grid(sig),stats.fit_tied(sig)):
        assert p['status']=='ok'
        assert not any(stats.fails(s,p) for s in sig)
    g=stats.fit_grid(sig)
    for p in g['pareto']:assert not any(stats.fails(s,dict(status='ok',**p)) for s in sig)


def test_fair_grid_never_sees_eval_correct_or_bug_labels():
    def r(pid,split,version,error):
        sig=stats.signature_numpy({'x':np.array([error])},{'x':np.array([0.])})
        return dict(case='example',dtype='bf16',mode='accuracy',variant='default',pair_id=pid,
                    split=split,version=version,status='ok',kind='gauss',signatures={'torch_same':sig,'float64':sig})
    rows=[r('train'+str(i),'calibration','after',.001) for i in range(10)]+[r('eval','eval','after',.1),r('eval','eval','before',.2)]
    key=(('example','bf16','accuracy','default'),'float64')
    p=runner.calibrate(rows)[key]
    rows[-1]=r('eval','eval','before',5.)
    assert p['fair_gauss_grid']==runner.calibrate(rows)[key]['fair_gauss_grid']
    assert stats.fails(rows[-2]['signatures']['float64'],p['fair_gauss_grid'])
    assert not stats.fails(rows[-2]['signatures']['float64'],p['post_grid'])


def test_end_to_end_ce_cpu_harness_and_result_export(tmp_path,monkeypatch):
    # Synthetic outputs validate wiring only; they are never exported as historical GPU evidence.
    s=spec('liger1329',dtype='fp16',kind='confident')
    original_inputs=sub.inputs
    monkeypatch.setattr(sub,'inputs',lambda sp:original_inputs(sp,'cpu'))
    def fake_kernel(mod,version,sp,inp):
        ref=sub.refs(sp,inp)
        out={k:v.to(sub.DTYPES[sp['dtype']]) for k,v in ref.items()}
        if version=='before':out['grad']=out['grad']+.1
        return out
    monkeypatch.setattr(sub,'run_kernel',fake_kernel)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    rows,bounds=[],[]
    runner.run_input(ROOT,s,dict(before=None,after=None),tmp_path,rows,bounds,'rn')
    assert len(rows)==4 and all(r['status']=='ok' for r in rows)
    assert {r['fixed_inputs'] for r in rows}=={True,False}
    assert len({r['input_sha256'] for r in rows})==1
    assert all(r['numoracle_certified'] for r in rows if r['version']=='before')
    assert all(not r['numoracle_certified'] for r in rows if r['version']=='after')
    assert {r['N_tot'] for r in rows}=={58}
    runner.finish(tmp_path,rows,bounds)
    assert (tmp_path/'paired_summary.csv').exists()
    assert len(json.loads((tmp_path/'errors.json').read_text()))==0


def test_correct_control_failure_stops_and_preserves_witness(tmp_path,monkeypatch):
    from experiments.counterexample import CampaignStop
    s=spec('liger1329',dtype='fp16',kind='gauss')
    inputs=sub.inputs
    monkeypatch.setattr(sub,'inputs',lambda sp:inputs(sp,'cpu'))
    def deliberately_bad(mod,version,sp,inp):
        return {k:(v+10.).to(sub.DTYPES[sp['dtype']]) for k,v in sub.refs(sp,inp).items()}
    monkeypatch.setattr(sub,'run_kernel',deliberately_bad)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    out=tmp_path/'run';out.mkdir()
    with pytest.raises(CampaignStop):
        runner.run_input(ROOT,s,dict(before=None,after=None),out,[],[],'rn')
    assert (tmp_path/'COUNTEREXAMPLE_1.md').exists()
    assert (tmp_path/'COUNTEREXAMPLE_1.pt').exists()


def test_hindsight_selects_one_fixed_feasible_pair():
    # Test the reporting metadata; an envelope is explicitly separate from the selected pair.
    s=stats.signature_numpy({'x':np.array([.1,10.1])},{'x':np.array([0.,10.])})
    rows=[]
    for v in ('before','after'):
        rows.append(dict(case='test',dtype='fp16',mode='accuracy',variant='default',pair_id='a',split='eval',
                         status='ok',kind='gauss',version=v,signatures={'float64':s,'torch_same':s}))
    p=runner.calibrate(rows)[(('test','fp16','accuracy','default'),'float64')]['post_grid_hindsight']
    assert p['status']=='ok' and isinstance(p['index'],int)
    assert not stats.fails(s,p)


def test_wilson_zero_and_mcnemar_exact():
    lo,hi=stats.wilson(0,20)
    assert lo==pytest.approx(0,abs=1e-16) and hi==pytest.approx(.1611251581,abs=1e-9)
    assert stats.wilson(0,0) is None
    assert stats.mcnemar([True]*5,[False]*5)['p_exact']==pytest.approx(.0625)


def test_nonfinite_correct_data_cannot_produce_valid_tolerance():
    s=stats.signature_numpy({'x':np.array([np.nan])},{'x':np.array([0.])})
    assert stats.fit_grid([s])['status']=='grid_exhausted'
    assert stats.fit_tied([s])['status']=='nonfinite_correct_output'


def test_summary_excludes_errors_and_unavailable_historical_tests():
    rows=[]
    for v in ('before','after'):
        rows.append(dict(case='example',dtype='fp16',mode='accuracy',variant='default',kind='gauss',shape=(1,1),
            fixed_inputs=False,split='eval',pair_id='one',version=v,status='ok',numoracle_certified=v=='before',
            numoracle_statistical=False,numoracle_combined=v=='before',historical_before_tolerance=None))
    rows.append(dict(rows[0],pair_id='error',status='kernel_error'))
    summary,_=runner.summarize(rows)
    o=next(r for r in summary if r['method']=='numoracle_certified')
    h=next(r for r in summary if r['method']=='historical_before_tolerance')
    assert o['n']==1 and o['clean_pairs']==1 and o['missing_or_error_pairs']==1
    assert h['n']==0 and h['status']=='not_applicable_or_unavailable'


def test_calibration_and_evaluation_seed_sets_are_disjoint():
    for c in runner.CASES:
        rows=list(sub.plans(c,True))
        cal=[r for r in rows if r['split']=='calibration']
        ev=[r for r in rows if r['split']=='eval']
        assert set(r['seed'] for r in cal)==set(range(1000,1010))
        assert all(r['kind']=='gauss' for r in cal)
        assert not set(r['seed'] for r in cal)&set(r['seed'] for r in ev)
        for variant in {runner.variant(r) for r in cal}:
            assert len({r['shape'] for r in cal if runner.variant(r)==variant})==1


@pytest.mark.parametrize('case',runner.CASES)
def test_both_pinned_source_versions_import(case):
    mods=load_pair(ROOT,case)
    assert set(mods)=={'before','after'}
    assert mods['before'] is not mods['after']


@pytest.mark.parametrize('case',runner.CASES)
def test_upstream_original_function_names_and_argument_bindings(case):
    suffix={'liger1329':'test/transformers/test_cross_entropy.py','liger1498':'test/transformers/test_layer_norm.py',
       'liger1433':'test/transformers/test_fused_linear_jsd.py','liger986':'test/transformers/test_geglu.py',
       'liger92':'test/transformers/test_rms_norm.py','unsloth10616':'tests/test_cross_entropy_softcap_padding.py',
       'unsloth10617':'tests/test_rmsnorm_gradient_layout.py'}[case]
    ns=upstream.native_namespace(ROOT,case,'after')
    if case=='liger92':upstream.import_defs(ROOT/case/'after'/suffix,['LlamaRMSNorm','GemmaRMSNorm'],ns)
    for fn,params,_ in upstream.native_jobs(case):
        upstream.import_defs(ROOT/case/'after'/suffix,[fn],ns)
        inspect.signature(ns[fn]).bind(**params)


def test_frozen_upstream_files_are_identical_and_oracle_is_current():
    manifest=json.loads((ROOT/'manifest.json').read_text())
    paths=list(manifest['files'])
    assert len(paths)==80 and not any('numoracle/' in p for p in paths)
    for p in paths:
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==manifest['files'][p]['sha256']
    assert Path(no.__file__).resolve().parents[1]==Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('dtype',['bf16','fp16'])
@pytest.mark.parametrize('gemma',[False,True])
def test_rms_torch_reference_matches_original_HF_class_backward(dtype,gemma):
    sp=spec('liger92',dtype=dtype,gemma=gemma,shape=(37,123))
    inp=sub.inputs(sp,'cpu');ns={'torch':torch,'nn':torch.nn}
    name='GemmaRMSNorm' if gemma else 'LlamaRMSNorm'
    upstream.import_defs(ROOT/'liger92/after/test/transformers/test_rms_norm.py',[name],ns)
    model=ns[name](hidden_size=123).to(sub.DTYPES[dtype])
    with torch.no_grad():model.weight.copy_(inp['W'])
    x=inp['X'].clone().requires_grad_();y=model(x)
    dx,dw=torch.autograd.grad(y,(x,model.weight),inp['dY'])
    ref=sub.refs(sp,inp,same=True)
    for k,v in {'Y':y,'dX':dx,'dW':dw}.items():torch.testing.assert_close(ref[k],v,atol=0,rtol=0)
    with no.options(fixed_inputs=False):S=sub.shadows(sp,inp,'parity')
    for k,v in ref.items():assert numoracle.check(v,S[k])['certified']['verdict']=='pass'


def test_jsd_native_helper_preserves_original_mixed_dtype_semantics():
    ns=upstream.native_namespace(ROOT,'liger1433','after')
    a=torch.tensor([1.,2.],dtype=torch.bfloat16);b=a.float()
    # The previous torch.testing.assert_close wrapper rejected this valid original assertion.
    ns['assert_verbose_allclose'](a,b,atol=.005,rtol=.05)
    with pytest.raises(AssertionError):ns['assert_verbose_allclose'](a,b+1,atol=.005,rtol=.05)


def test_native_rms_offsets_preserve_original_float_parameter_types():
    for _,params,_ in upstream.native_jobs('liger92'):
        assert type(params['offset']) is float
