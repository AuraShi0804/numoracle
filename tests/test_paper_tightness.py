"""Regression for Figure 1's minimum passing tolerance and independent RMS precision plan."""
import math
import pytest
import torch
from experiments import liger_subjects as L
from experiments.paper_tightness import minimum_tied_tolerance, rms_emulate
from numoracle.check import check_kernel


def test_minimum_tied_tolerance_passes_and_predecessor_fails():
    r = torch.tensor([0., 2., -100.], dtype=torch.float64)
    o = torch.tensor([.01, 2.03, -101.1], dtype=torch.float64)
    t = minimum_tied_tolerance(o, r)
    assert bool(((o-r).abs() <= t+t*r.abs()).all())
    prev = math.nextafter(t, 0.)
    assert not bool(((o-r).abs() <= prev+prev*r.abs()).all())
    assert minimum_tied_tolerance(r, r) == 0


@pytest.mark.parametrize('family', ['gauss', 't3', 'outlier', 'degen'])
def test_rms_backward_emulation_covers_both_outputs_and_orders(family):
    inp = L.make_inputs('rms_norm', (65, 127), 'bf16', 17, family, 'cpu')
    refs = L.ref_rms_norm(inp)
    for chunked in (False, True):
        outputs = rms_emulate(inp, chunked)
        r = check_kernel({k:(v, refs[k]) for k,v in outputs.items()})
        assert r['certified']['verdict']=='pass', r
        assert r['certified']['details']['N_tot'] == 2*65*127+127
