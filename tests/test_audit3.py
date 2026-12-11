"""Regressions from the third mathematical audit (F1, F3, F4, F6). Each test is a counterexample to the previous code."""
import importlib
import math

import torch

from numoracle import formats as fm
from numoracle import quant as q
from numoracle import shadow as no

ck = importlib.import_module("numoracle.check")
torch.set_num_threads(1)


# ---------------------------------------------------------------- F1: incidence of shared events (multiplicity)
def test_where_roll_duplication_is_covered():
    """12 stages of where(mask, y, roll(y)) leave input event 0 at all 4096 positions. A model execution with
    xi = +-2^-9 (allowed by A1 for bf16 at 1) then has sum error exactly +-8; the old code bounded it by 1.41."""
    n = 4096
    x = no.round_to(no.Shadow(torch.ones(n, dtype=torch.float64)), fm.BF16)
    y, idx = x, torch.arange(n)
    for j in range(12):
        y = no.where((idx % (2 ** (j + 1))) < 2 ** j, y, no.roll(y, 2 ** j, 0))
    z = no.sum(y, 0, acc=None, out=None)
    assert float(z.bound()) >= 8
    for sign in (-1, 1):
        o = torch.tensor(n + sign * n * 2.0 ** -9, dtype=torch.float64)
        assert ck.check(o, z)["certified"]["verdict"] == "pass"


def test_offset_slices_count_a_shared_event_twice():
    """x[:-1] + x[1:] holds the middle rounding event at two positions; the sum's proxy must cover (2 q)^2."""
    x = no.round_to(no.Shadow(torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)), fm.BF16)
    y = no.add(x[:-1], x[1:], out=None)
    z = no.sum(y, 0, acc=None, out=None)
    q_mid = float(next(iter(x.comps.values())).W[1])
    assert float(z.R()) ** 2 >= (2 * q_mid) ** 2 * (1 - 1e-12)


def test_equal_offset_slices_keep_one_position_map():
    """Two views with the same offset place each event at the same position: no extra multiplicity."""
    x = no.round_to(no.Shadow(torch.rand(8, dtype=torch.float64)), fm.BF16)
    a, b = x[1:5], x[1:7][:4]
    assert all(c.mult.get(0, 1) == 1 for c in no.add(a, b, out=None).comps.values())


def test_merge_of_moved_shared_components_sums_multiplicity():
    """_merge of two components that share events at different positions must not take the max."""
    x = no.round_to(no.Shadow(torch.rand(6, dtype=torch.float64)), fm.BF16)
    y = no.where(torch.tensor([True, False] * 3), x, no.flip(x, 0))
    assert any(c.mult.get(0, 1) >= 2 for c in y.comps.values())


# ---------------------------------------------------------------- F4: outside A3 is inconclusive, never pass/fail
def test_nonfinite_reference_values_are_inconclusive():
    assert ck.check(torch.tensor(float("nan")), no.div(no.Shadow(0.), no.Shadow(0.)))["certified"]["verdict"] == "inconclusive"
    assert ck.check(torch.tensor(float("inf")), no.div(no.Shadow(1.), no.Shadow(0.)))["certified"]["verdict"] == "inconclusive"


def test_ordinary_cast_overflow_is_inconclusive():
    z = no.round_to(no.Shadow(1e6), fm.FP16)
    assert ck.check(torch.tensor(float("inf")), z)["certified"]["verdict"] == "inconclusive"


def test_finite_reference_with_nonfinite_output_still_fails():
    z = no.round_to(no.Shadow(1.0), fm.BF16)
    assert ck.check(torch.tensor(float("nan")), z)["certified"]["verdict"] == "fail"
    assert ck.check(torch.tensor(float("inf")), z)["certified"]["verdict"] == "fail"


# ---------------------------------------------------------------- F3: quantizer envelope
def test_quantizer_grid_spacing_taken_after_division_error():
    """r_max just below a binade boundary: the fp32 division may cross it, so the grid half-spacing is the larger one."""
    f = fm.E4M3
    r = torch.tensor([2.0 * (1 - 2.0 ** -30)], dtype=torch.float64)
    E, _, _ = q._element_error(r, torch.zeros_like(r), torch.ones_like(r), torch.ones_like(r), f)
    assert float(E) >= float(fm.ulp(torch.tensor([2.0], dtype=torch.float64), f)) / 2


def test_quantizer_clip_possible_elements_charge_division_event_to_D():
    """The amax element maps to max_f exactly; clipping is possible, so D carries the division event."""
    f = fm.E4M3
    a = torch.tensor([448.0, 1.5], dtype=torch.float64)
    E, D, _ = q._element_error(a, torch.zeros_like(a), torch.ones_like(a), torch.ones_like(a), f)
    assert float(D[0]) >= 2 * (fm.FP32.u * 448 + fm.FP32.eta) * (1 - 1e-12)
    assert float(D[1]) == 0.0


# ---------------------------------------------------------------- F6: softmax shift of perturbed values
def test_softmax_shift_exact_for_exact_inputs_and_max_rule_otherwise():
    x = no.Shadow(torch.randn(4, 9, dtype=torch.float64))
    assert float(no.shift_max(x, -1).D.abs().max()) == 0.0
    xr = no.round_to(no.mul(x, 3.0, out=None), fm.BF16)
    m = no.shift_max(xr, -1)
    assert torch.all(m.D >= xr.E_hp().amax(-1, keepdim=True) * (1 - 1e-12))
