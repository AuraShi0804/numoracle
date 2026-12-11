"""Compositional incidence checks against explicit independent primitive events.

The final dimension of each coefficient tensor enumerates independent, centered
Rademacher events with unit variance. Transforming those coefficients in parallel
gives the exact variance and support, independently of the oracle's metadata.
"""
import math

import pytest
import torch

from numoracle import formats as fm
from numoracle import shadow as no


def _source(shape):
    ones = torch.ones(shape, dtype=torch.float64)
    c = no.Comp(ones, ones, ones, ones, orig={no.new_id()})
    x = no.Shadow(torch.zeros_like(ones), comps={frozenset(): c})
    events = torch.eye(math.prod(shape), dtype=torch.float64).reshape(*shape, -1)
    return x, events


def _check(x, events):
    """Check the semantic support cap and the exact independent-event variance."""
    assert len(x.comps) == 1
    key, comp = next(iter(x.comps.items()))
    support = events != 0
    for axis in sorted(key, reverse=True):
        support = support.any(axis)
    counts = support.reshape(-1, events.shape[-1]).sum(0)
    assert int(counts.max()) <= comp.incidence
    variance = events.square().sum(-1)
    assert torch.all(x.R().square() >= variance * (1 - 1e-12))


def _reduce_all(x, events):
    _check(x, events)
    while x.ndim:
        x = no.sum(x, 0, acc=None, out=None)
        events = events.sum(0)
        _check(x, events)
    return x, events


def test_cat_hidden_roll_original_4096_event_witness():
    """Selecting the second cat column must retain its different whole position map."""
    n = 4096
    y = no.round_to(no.Shadow(torch.ones(n, dtype=torch.float64)), fm.BF16)
    idx = torch.arange(n)
    for j in range(12):
        moved = no.roll(y, 2 ** j, 0)
        moved = no.cat([no.reshape(y, (n, 1)), no.reshape(moved, (n, 1))], 1)[:, 1]
        y = no.where((idx % (2 ** (j + 1))) < 2 ** j, y, moved)
    z = no.sum(y, 0, acc=None, out=None)
    # All entries contain the same legal A1 event xi = +/-2^-9.
    assert float(z.bound()) >= n * 2.0 ** -9


@pytest.mark.parametrize("cat_axis", [0, 1])
def test_two_slices_of_one_cat_keep_distinct_maps(cat_axis):
    x, events = _source((8,))
    y, moved = no.roll(x, 1, 0), events.roll(1, 0)
    if cat_axis == 0:
        joined = no.cat([no.unsqueeze(x, 0), no.unsqueeze(y, 0)], 0)
        a, b = joined[0, :], joined[1, :]
    else:
        joined = no.cat([no.unsqueeze(x, 1), no.unsqueeze(y, 1)], 1)
        a, b = joined[:, 0], joined[:, 1]
    mask = torch.arange(8) % 2 == 0
    z = no.where(mask, a, b)
    coeff = torch.where(mask[:, None], events, moved)
    final, exact = _reduce_all(z, coeff)
    assert float(exact.square().sum()) == 16
    assert float(final.R().square()) >= 16


@pytest.mark.parametrize("cat_axis", [0, 1])
def test_cat_permute_reshape_offset_slice_composition(cat_axis):
    x, events = _source((3, 4))
    y = no.cat([x, no.roll(x, 1, 0), no.flip(x, 1)], cat_axis)
    coeff = torch.cat([events, events.roll(1, 0), events.flip(1)], cat_axis)
    _check(y, coeff)
    y = no.reshape(no.transpose(y, 0, 1), (36,))
    coeff = coeff.transpose(0, 1).reshape(36, 12)
    _check(y, coeff)
    y = no.add(y[1:-1], y[2:], out=None)
    coeff = coeff[1:-1] + coeff[2:]
    _reduce_all(y, coeff)


def test_transpose_where_incidence_survives_two_reductions():
    """Each original row/column has multiplicity one, but projection merges lines."""
    n = 5
    x, events = _source((n, n))
    mask = torch.ones((n, n), dtype=torch.bool).triu()
    y = no.where(mask, x, no.transpose(x, 0, 1))
    coeff = torch.where(mask[..., None], events, events.transpose(0, 1))
    z, exact = _reduce_all(y, coeff)
    assert float(exact.square().sum()) == 2 * n * n - n
    assert float(z.R().square()) >= 2 * n * n - n


def test_row_dependent_gather_moves_an_event_across_shared_rows():
    n = 5
    x, events = _source((n,))
    x = no.expand(no.unsqueeze(x, 0), (n, n))
    events = events[None, ...].expand(n, n, n)
    index = (torch.arange(n)[None, :] - torch.arange(n)[:, None]) % n
    y = no.gather(x, 1, index)
    coeff = torch.gather(events, 1, index[..., None].expand(n, n, n))
    _check(y, coeff)
    # Retain one event at a different column on each shared row. Without the
    # gather incidence update, reducing rows then columns undercounts n^2 as n.
    mask = index == 0
    y = no.where(mask, y, no.Shadow(torch.zeros((n, n))))
    coeff = coeff * mask[..., None]
    z, exact = _reduce_all(y, coeff)
    assert float(exact.square().sum()) == n * n
    assert float(z.R().square()) >= n * n


def test_repeated_index_select_and_repeat_shared_and_private_axes():
    x, events = _source((3, 4))
    index = torch.tensor([2, 0, 2, 2])
    y = no.index_select(x, 0, index)
    coeff = events.index_select(0, index)
    _check(y, coeff)
    for axis in (0, 1):
        y = no.repeat(y, 2, axis)
        repeats = [1, 1, 1]
        repeats[axis] = 2
        coeff = coeff.repeat(*repeats)
        _check(y, coeff)
    _reduce_all(y, coeff)


def test_cumsum_projection_preserves_cross_row_incidence():
    x, events = _source((4, 4))
    mask = torch.ones((4, 4), dtype=torch.bool).triu()
    y = no.where(mask, x, no.transpose(x, 0, 1))
    coeff = torch.where(mask[..., None], events, events.transpose(0, 1))
    y = no.cumsum(y, 1, acc=None, out=None)[:, -1]
    coeff = coeff.cumsum(1)[:, -1]
    _reduce_all(y, coeff)


def test_matmul_projection_preserves_cross_row_incidence():
    x, events = _source((4, 4))
    mask = torch.ones((4, 4), dtype=torch.bool).triu()
    y = no.where(mask, x, no.transpose(x, 0, 1))
    coeff = torch.where(mask[..., None], events, events.transpose(0, 1))
    weights = torch.ones((4, 2), dtype=torch.float64)
    # The RZ accumulation profile adds only a deterministic bound, so the sole
    # random component remains the explicitly enumerated source events.
    with no.options(acc_mode=("rz", 16)):
        y = no.matmul(y, no.Shadow(weights), out=None)
    coeff = torch.einsum("ije,jk->ike", coeff, weights)
    _reduce_all(y, coeff)


def test_disjoint_cat_and_identical_map_add_do_not_inflate_incidence():
    x, _ = _source((7,))
    y, _ = _source((7,))
    joined = no.cat([x, y], 0)
    assert next(iter(joined.comps.values())).incidence == 1
    doubled = no.add(x, x, out=None)
    assert next(iter(doubled.comps.values())).incidence == 1
    s = no.sum(doubled, 0, acc=None, out=None)
    assert float(s.R().square()) == pytest.approx(4 * 7)


def test_reshape_of_mixed_shared_group_cannot_expand_quotient_support():
    x, events = _source((3,))
    x = no.expand(no.unsqueeze(x, 0), (4, 3))
    coeff = events[None, ...].expand(4, 3, 3)
    y = no.reshape(x, (2, 6))
    coeff = coeff.reshape(2, 6, 3)
    _reduce_all(y, coeff)
