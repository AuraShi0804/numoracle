"""A5 review witnesses and contract regressions; CPU only."""
import math

import pytest
import torch

from numoracle import shadow as no, formats as fm
from numoracle.check import check, check_kernel, check_max, check_rounded, certified_bound
from experiments.step0 import pick_acc_mode

F64 = torch.float64


def test_a5_w1_large_nu():
    with no.options(fixed_inputs=True), pytest.warns(RuntimeWarning, match='n.u >= 1'):
        S = no.sum(no.shadow(torch.ones(257, dtype=F64)), 0, acc='bf16', out=None)
    o = torch.tensor(0., dtype=F64)
    for _ in range(257):
        o = fm.rn(o + 1, 'bf16')
    assert o == 256 and S.bound() > 0
    assert check_max(o, S)['verdict'] == 'pass'


def test_a5_w2_accumulation_underflow():
    with no.options(fixed_inputs=True):
        A = torch.full((1, 2), 2.**-75, dtype=F64)
        S = no.matmul(no.shadow(A), no.shadow(A.T), acc='fp32', out='fp32')
    o = torch.tensor(0., dtype=F64)
    for k in range(2):
        o = fm.rn(o + A[0,k] * A[0,k], 'fp32')
    r = check_max(o, S)
    assert o == 0 and r['verdict'] == 'pass' and r['details']['max_ratio'] <= 1


def test_a5_w3_semantic_cast():
    with no.options(fixed_inputs=True):
        S = no.cast(no.Shadow(torch.tensor(0., dtype=F64), D=.1), 'bf16', semantic=True)
    o = fm.rn(torch.tensor(.1, dtype=F64), 'bf16')
    assert S.bound() >= .10009765625
    assert check_max(o, S)['verdict'] == check_rounded(o, S)['verdict'] == 'pass'


def test_a5_w4_provenance_after_amax():
    g = torch.Generator().manual_seed(7)
    x = 1.5 + (torch.randint(0, 2, (4096, 1), generator=g).double()*2-1)*(3*2**-10)
    a = no.shadow(x)
    b = no.sub(no.cast(a, 'bf16'), a, out=None)
    m = no.amax(b, dim=1, keepdim=True, absolute=False)
    assert m.dorig >= b.orig() and no._order(m,b) is None
    with no.options(ordered_products=True):
        S = no.sum(no.reshape(no.mul(m,b,out=None), (-1,)), 0, acc='fp32', out='fp32')
    k = x.bfloat16().double()-x
    o = (k.amax(1, keepdim=True)*k).sum().float()
    assert o == .03515625 and check_max(o,S)['verdict'] == 'pass'


@pytest.mark.parametrize('fmt', ['bf16','fp16','fp32','e4m3','e5m2','e2m1'])
def test_a5_revised_rounding_underflow_stays_in_component(fmt):
    f = fm.get(fmt)
    S = no.cast(no.shadow(torch.tensor(f.eta, dtype=F64)), fmt)
    assert S.D == 0
    assert torch.allclose(S.Wt(), torch.tensor(f.u*f.eta + f.eta, dtype=F64), atol=0, rtol=1e-15)
    assert check_max(fm.rn(S.v,f),S)['verdict'] == 'pass'
    with no.options(fixed_inputs=True):
        fixed = no.cast(no.shadow(torch.tensor(f.eta, dtype=F64)), fmt)
    # Moving eta between D and W leaves the fixed-input upper bound unchanged.
    assert fixed.bound() == f.u*f.eta + f.eta


def test_a5_cumsum_prefixes_and_rz_underflow():
    with no.options(fixed_inputs=True):
        x = torch.full((4,), 2.**-150, dtype=F64)
        S = no.cumsum(no.shadow(x),0,out='fp32')
        with no.options(acc_mode=('rz',2)):
            Z = no.cumsum(no.shadow(x),0,out=None)
    o=[]; acc=torch.tensor(0.,dtype=F64)
    for v in x:
        acc=fm.rn(acc+v,'fp32');o.append(acc)
    assert check_max(torch.stack(o),S)['verdict']=='pass'
    assert torch.all(Z.D >= torch.arange(1,5,dtype=F64)*2*fm.FP32.eta)


def test_a5_kernel_shared_budget():
    a=no.cast(no.shadow(torch.tensor([1.1,2.2],dtype=F64)),'bf16')
    b=no.cast(no.shadow(torch.tensor([3.3,4.4,5.5],dtype=F64)),'bf16')
    outputs={'a':(fm.rn(a.v,'bf16'),a),'b':(fm.rn(b.v,'bf16'),b)}
    r=check_kernel(outputs,delta=1e-6)
    assert r['verdict']=='pass'
    for v in r['outputs'].values():
        for c in v['certified']['details']['checks']:
            assert c['details']['N']==5
            assert c['details']['lam']==math.sqrt(2*math.log(8*5/1e-6))
    outputs['a']=(torch.full_like(a.v,1000),a)
    assert check_kernel(outputs)['verdict']=='fail'


def test_a5_kernel_intermediate_budget_is_whole_call():
    a=no.cast(no.shadow(torch.tensor([1.],dtype=F64)),'bf16')
    b=no.cast(no.shadow(torch.tensor([1.],dtype=F64)),'bf16')
    a.m_int=b.m_int=int(.75e-6/(4*math.exp(-40.5)))
    assert check_max(a.v,a)['verdict']=='pass'
    with pytest.raises(AssertionError,match='whole-kernel'):
        check_kernel({'a':(a.v,a),'b':(b.v,b)})
    a.m_int=10**12
    with pytest.raises(AssertionError): check_rounded(a.v,a)


@pytest.mark.parametrize('built',[False,True])
def test_a5_fixed_mode_is_persistent_and_mismatch_errors(built):
    with no.options(fixed_inputs=built):
        S=no.cast(no.shadow(torch.tensor([1.1],dtype=F64)),'bf16')
    assert S.fixed_inputs==built and S.pre.fixed_inputs==built
    T=no.mul(no.reshape(S,(1,1)),2.,out='bf16')
    assert T.fixed_inputs==built
    o=fm.rn(S.v,'bf16')
    assert check(o,S)['certified']['verdict']=='pass'
    for fun in (check,check_max,check_rounded):
        with pytest.raises(ValueError,match='construction mode'):fun(o,S,fixed_inputs=not built)
    with pytest.raises(ValueError):check_kernel({'a':(o,S)},fixed_inputs=not built)


def test_a5_semantic_overflow_is_uncertified_through_shape_and_product():
    S=no.cast(no.shadow(torch.tensor([70000.],dtype=F64)),'fp16',semantic=True)
    assert S.no_finite_bound
    for o in (torch.tensor([math.inf]),torch.tensor([65504.])):
        assert check_max(o,S)['verdict']==check_rounded(o,S)['verdict']=='inconclusive'
    T=no.mul(no.reshape(S,(1,1)),0.,out=None)
    assert T.no_finite_bound and check_max(torch.zeros((1,1)),T)['verdict']=='inconclusive'


def test_a3_uncertified_divisor_is_inconclusive_not_pass_or_fail():
    a=no.cast(no.shadow(torch.tensor([1.],dtype=F64)),'bf16')
    y=no.add(no.sub(a,a,out=None),2.0**-10,out=None)
    q=no.div(no.shadow(torch.tensor([1.],dtype=F64)),y,out=None)
    assert torch.isinf(q.D).all()
    rep=check_max(torch.tensor([2.0**10]),q)
    assert rep['verdict']=='inconclusive' and rep['details']['n_uncertified']==1


def test_a5_dorig_survives_linear_shape_and_nonlinear_maps():
    x=no.cast(no.shadow(torch.tensor([[.2,.3]],dtype=F64)),'bf16')
    m=no.amax(x,1,keepdim=True)
    for y in (no.add(m,1.),no.sum(m,0),no.cat([m,m],0),no.transpose(m,0,1),
              no.cast(m,'fp16'),no.div(m,2.),no.exp(m),no.cast(x,'bf16',semantic=True)):
        assert y.dorig>=x.orig()
    assert no.mul(x,x,out=None).dorig>=x.orig()


def test_a5_impl_allowance_and_outward_interval():
    S=no.cast(no.Shadow(torch.tensor([1.],dtype=F64),D=2.**-9),'bf16')
    expected=(1+2.**-15)*S.bound()+2.**-40*S.v.abs()
    assert torch.equal(certified_bound(S),expected)
    B=certified_bound(S.pre)
    hi=fm.rn(torch.nextafter(S.pre.v+B,torch.full_like(B,math.inf)),'bf16')
    assert check_rounded(hi,S)['verdict']=='pass'


def test_a5_calibration_two_sided():
    assert pick_acc_mode([('tl.dot',256,.1,1.,1.)])[0]=='rn'
    assert pick_acc_mode([('tl.dot',256,-10.,.1,12.)])[0][0]=='rz'
    with pytest.raises(ValueError,match='positive'):pick_acc_mode([('tl.dot',256,10.,.1,12.)])
    with pytest.raises(ValueError):pick_acc_mode([])
    with pytest.raises(ValueError):pick_acc_mode([('tl.dot',1,-10.,.1,12.)])


def test_a5_kernel_checks_fp32_final_rounding_too():
    S=no.cast(no.shadow(torch.tensor([1+3*2.**-25],dtype=F64)),'fp32')
    report=check_kernel({'fp32':(fm.rn(S.v,'fp32'),S)})
    checks=report['outputs']['fp32']['certified']['details']['checks']
    assert report['verdict']=='pass'
    assert [c['check'] for c in checks]==['check_max','check_rounded']
    assert all(c['details']['N']==1 for c in checks)


def test_tensor_core_alignment_witness_a100():
    """A100 tl.dot (fp16/bf16 inputs, fp32 accumulation), measured: one product 1 and fifteen products 2^-25 in a
    K=16 reduction return exactly 1.0; every small product is lost in alignment. The block-truncation charge used in
    the first campaigns (ceil(K/b) 2u S) is exceeded 1.87x; the alignment charge must cover it."""
    a = torch.zeros(1, 16, dtype=F64); b = torch.zeros(16, 1, dtype=F64)
    a[0, :] = 2.0 ** -12; b[:, 0] = 2.0 ** -13; a[0, 0] = 1.0; b[0, 0] = 1.0
    with no.options(acc_mode=('rz', 8), fixed_inputs=True):
        S = no.matmul(no.shadow(a), no.shadow(b), out=None)
    exact = 1.0 + 15 * 2.0 ** -25
    assert abs(float(S.v) - exact) < 1e-15
    assert check_max(torch.tensor([[1.0]]), S)['verdict'] == 'pass'
