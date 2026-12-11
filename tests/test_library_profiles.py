"""A5.10: tail saturation, LIB coverage and step-0 overflow accounting."""
import math

import pytest
import torch
import torch.nn.functional as F

from experiments import step0
from numoracle import formats as fm, refs as R, shadow as no
from numoracle.check import check, check_max
from tests.emulations import swiglu_bwd_liger


@pytest.mark.parametrize('profile', ['accurate', 'triton_fast'])
def test_counterexample_1_fixed_inputs(profile):
    with no.options(profile=profile, fixed_inputs=True):
        a = torch.tensor([-80., -88.5, -89., -90., -100.], dtype=torch.bfloat16)
        b = g = torch.ones_like(a)
        af = a.float().requires_grad_(True)
        F.silu(af).sum().backward()
        da, db = swiglu_bwd_liger(a.float(), b.float(), g.float())
        sy = R.swiglu(no.shadow(a), no.shadow(b))
        sda, sdb = R.swiglu_bwd(no.shadow(a), no.shadow(b), no.shadow(g))
        for output, S in [(F.silu(a.float()), sy), (a.float()*torch.sigmoid(a.float()), sy),
                          (da, sda), (af.grad, sda), (db, sdb)]:
            r = check(output.bfloat16(), S)
            assert r['certified']['verdict'] == 'pass', r
            assert r['statistical']['verdict'] == 'inconclusive'


@pytest.mark.parametrize('profile', ['accurate', 'triton_fast'])
def test_library_floor_covers_every_unary_lib_path(profile):
    for name, (f, _, _, domain) in no._UNARY.items():
        x = torch.tensor([1., 90., 100.] if domain != 'all' else [-100., -90., 0., 100.], dtype=torch.float64)
        S = no.unary(name, no.shadow(x), lib=profile)
        if profile == 'accurate' and name in no.CORRECTLY_ROUNDED:
            assert bool((S.D == 0).all()) and S.ncomp > 0  # A5.8: no LIB for sqrt_rn
            continue
        expected = no._lib_point_bound(name, x, profile, fm.FP32.u) + 2.**-96
        # A3 guard: where the fp32 result may overflow (here exp(100)), there is no finite certificate.
        expected = torch.where(f(x).abs() + expected > fm.FP32.max, torch.full_like(expected, math.inf), expected)
        assert torch.equal(S.D, expected), name
        assert not S.comps, name  # the complete library allowance is deterministic
    zero = no.div(no.shadow(torch.tensor([0.], dtype=torch.float64)), 100., lib='triton_fast')
    assert float(zero.D[0]) == 2.**-96 and not zero.comps


def test_library_floor_retains_larger_format_eta():
    for profile in ('accurate', 'triton_fast'):
        S = no.tanh(no.shadow(torch.tensor(0., dtype=torch.float64)), out='fp16', lib=profile)
        assert S.D == fm.FP16.eta


def test_step0_extremes_and_nonfinite_outputs_are_not_filtered():
    g = torch.Generator().manual_seed(0)
    for _, _, spec, _, _, _ in step0.FUNCS:
        x = step0._math_inputs(spec, 16, g, 'cpu')
        assert bool((x == 100).any())
        if spec.startswith('lin:'):
            assert bool((x == -100).any()) and bool((x == -90).any())
        else:
            assert bool((x > 0).all())
    x = torch.tensor([0., 100.])
    exact = x.double().exp()
    r = step0._accuracy_record('exp', 'accurate', x, torch.full_like(x, math.inf), exact,
                              step0._bound('exp', 'accurate', x.double()))
    assert r['checked'] == 1 and r['output_overflow_excluded'] == 1
    assert r['nonfinite_output'] == 1 and r['max_ratio'] == math.inf
    S = no.exp(no.shadow(x.double()), lib='accurate')
    rep = check_max(x.exp(), S)  # a floor cannot certify true output overflow; A3 makes it uncertified, never a pass
    assert rep['verdict'] == 'inconclusive' and rep['details']['n_uncertified'] == 1 and rep['details']['n_fail'] == 0
