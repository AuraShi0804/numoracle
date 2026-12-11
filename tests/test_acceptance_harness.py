"""Bookkeeping and RNG regression checks; no numerical-contract assumptions."""
import torch

from tests import acceptance as A


def test_summary_distinguishes_inconclusive_from_false_alarm(monkeypatch):
    monkeypatch.setattr(A, 'compare_baseline', lambda results: None)
    common = dict(kind='correct', required=False, stat='pass', mom_u=None, mom_w=None,
                  ratio=0.5, Zu=None, Zw=None, flips=None, budget=None, model=None, DB=0.1)
    rows = [dict(common, cert=verdict) for verdict in ('pass', 'fail', 'inconclusive')]
    result = A.summarize({('gemm', 'correct emulation'): rows})['gemm']['sound'][0]
    assert result['n'] == 3
    assert result['cert_fa'] == 1
    assert result['cert_inc'] == 1


def test_run_reproduces_global_rng_inputs_and_preserves_caller_state(monkeypatch):
    def builder(seed, family):
        # Chi2.sample uses the global RNG, as in the Student-t input generator.
        output = torch.distributions.Chi2(3.).sample((4,))
        return [('mock', None, {'correct': ('correct', output, False)})]

    monkeypatch.setattr(A, '_eval', lambda op, shadow, output: dict(samples=output.tolist()))
    torch.manual_seed(271828)
    before = torch.random.get_rng_state().clone()
    first = A.run(8, verbose=False, builders=[builder])
    assert torch.equal(before, torch.random.get_rng_state())
    torch.manual_seed(314159)
    second = A.run(8, verbose=False, builders=[builder])
    assert first == second
    assert [r['seed'] for r in first[('mock', 'correct')]] == [10000 + 97 * t for t in range(8)]
