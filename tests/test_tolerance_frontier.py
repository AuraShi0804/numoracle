"""T4 regression checks: retained outputs, honest heldout selection, paired mutant unit, and audit witnesses."""
import numpy as np
import torch

import numoracle.shadow as no
from experiments.output_stats import by_output, OutputStatistics
from experiments.tolerance_frontier import fit_tune, tolerance_flags, outcomes


def row(i, phase='main', kind='correct', variant='correct', config='mean', identical=''):
    return dict(run_id=i, phase=phase, kind=kind, variant=variant, config=config, subject='cross_entropy',
                dtype='bf16', shape='64x128', seed='0', data='gauss', status='ok', identical=identical)


def test_separate_output_statistics_and_witnesses(tmp_path):
    outs = dict(loss=torch.tensor([1.125, 2.0]), grad=torch.tensor([10.0, -1.0]))
    refs = dict(loss=torch.tensor([1.0, 2.0]), grad=torch.tensor([9.0, -.75]))
    shadows = {k: no.shadow(v) for k, v in refs.items()}
    grid = np.array([0., .125, .5])
    records = by_output(outs, refs, shadows, audit=True, grid=grid, chunk=4)
    assert records[0]['c'][0] < records[1]['c'][0]
    for record in records:
        name = record['output']
        error = (outs[name].double() - refs[name].double()).abs().numpy()
        mag = refs[name].double().abs().numpy()
        np.testing.assert_allclose(record['f'][0], (error[:, None] - mag[:, None]*grid).max(0))
        for j, index in enumerate(record['index'][0, :-1]):
            assert record['witness'][0, j, 0] == float(outs[name][index])
            assert record['witness'][0, j, 1] == float(refs[name][index])
    # Default-grid round trip preserves output identity and numeric precision.
    store = OutputStatistics()
    store.append(4, by_output(outs, refs, shadows, audit=True))
    store.save(tmp_path / 'stats.npz')
    with np.load(tmp_path / 'stats.npz', allow_pickle=False) as z:
        assert list(z['run_id']) == [4, 4]
        assert list(z['output']) == ['loss', 'grad']
        assert z['f'].dtype == np.float64


def test_fit_never_uses_heldout_or_mutant_values_and_separates_reductions():
    runs = {0: row(0, 'tune'), 1: row(1), 2: row(2, 'tune', config='none')}
    stats = dict(run_id=np.array([0, 0, 1, 2]), output=np.array(['loss', 'grad', 'loss', 'loss']),
                 c=np.array([[.001], [.1], [99.], [.2]]))
    fit = fit_tune(runs, stats, 0, diagonal=True)
    assert fit[('cross_entropy', 'bf16', 'mean', 'loss')] == .001
    assert fit[('cross_entropy', 'bf16', 'mean', 'grad')] == .1
    assert fit[('cross_entropy', 'bf16', 'none', 'loss')] == .2
    flags, _ = tolerance_flags(runs, stats, fit, 0, 2, diagonal=True)
    assert flags[0] is False and flags[1] is True and flags[2] is False


def test_mutant_unit_and_paired_correct_gate():
    runs = {0: row(0), 1: row(1, kind='mutant', variant='M2#0', identical='0'),
            2: row(2, config='none'), 3: row(3, kind='mutant', variant='M2#0', config='none', identical='0')}
    flags = {0: True, 1: True, 2: False, 3: True}
    rates, kills = outcomes(runs, flags, 'main', {})
    assert rates['correct'] == (1, 2, 0)
    assert kills == {('cross_entropy', 'M2#0'): True}
    flags[3] = False
    _, kills = outcomes(runs, flags, 'main', {})
    assert kills == {('cross_entropy', 'M2#0'): False}


def test_nonfinite_and_missing_fit_not_silently_passed():
    runs = {0: row(0, 'tune'), 1: row(1)}
    stats = dict(run_id=np.array([0, 1]), output=np.array(['loss', 'grad']), c=np.array([[np.inf], [1.]]))
    fit = fit_tune(runs, stats, 0, diagonal=True)
    assert fit == {}
    flags, _ = tolerance_flags(runs, stats, fit, 0, 1, diagonal=True)
    assert flags == {0: None, 1: None}
