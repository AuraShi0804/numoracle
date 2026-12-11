"""Regression tests for the reported v1 mutant STOP and read-only-token delivery."""
import csv
import importlib
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest
import torch

from experiments.t10.baseline import Baseline, identity
from experiments.t10.campaign import base_row, one_case, Stop
from experiments.t10.checks import SETTINGS
from experiments.t10.report import summarize
from experiments.t10.storage import Journal, atomic_json

no = importlib.import_module('numoracle.shadow')


def baseline_fixture(rows):
    baseline = Baseline.__new__(Baseline)
    baseline.lookup = {identity(r): r for r in rows}
    return baseline


def row_fixture(kind='mutant', identical=False):
    return dict(library='liger', phase='main', subject='swiglu', dtype='fp32',
                shape='37x1000', seed=0, data='gauss', config='default', variant='M6#0',
                kind=kind, identical=identical, heldout=False)


@pytest.mark.parametrize('old_flag,new_flag', [('1', False), ('0', True)])
@pytest.mark.parametrize('old_kill,verdict', [('0', 'fail'), ('1', 'pass'), ('0', 'pass')])
def test_changed_mutant_output_is_annotated_even_when_verdict_matches(old_flag, new_flag, old_kill, verdict):
    row = row_fixture(identical=new_flag)
    baseline = baseline_fixture([dict(row, identical=old_flag, status='ok', numoracle=old_kill)])
    comparison = baseline.compare(row, verdict)
    assert comparison['reason'] == 'nondeterministic_kernel_output'
    assert comparison['current_identical'] is new_flag


@pytest.mark.parametrize('kind,old_flag,new_flag', [
    ('correct', '', None), ('equivalent', '1', False), ('equivalent', '0', True)])
def test_correct_kernels_and_equivalent_variants_remain_strict(kind, old_flag, new_flag):
    row = row_fixture(kind, new_flag)
    baseline = baseline_fixture([dict(row, identical=old_flag, status='ok', numoracle='0')])
    assert baseline.compare(row, 'pass') is None
    assert baseline.compare(row, 'fail')['reason'] == 'full does not reproduce stored final verdict'
    assert baseline.compare(row, None, 'crash')['reason'] == 'full does not reproduce stored final verdict'


@pytest.mark.parametrize('old_flag,new_flag', [('0', False), ('1', True)])
@pytest.mark.parametrize('old_kill,verdict', [('0', 'fail'), ('1', 'pass')])
def test_mutant_verdict_change_with_same_identical_flag_is_recorded_not_stopped(old_flag, new_flag, old_kill, verdict):
    # Unsloth CE fp16 5x12345 seed 6 M6#1: archived identical=0, ratio=inf, fail; rerun identical=0, pass.
    row = row_fixture(identical=new_flag)
    baseline = baseline_fixture([dict(row, identical=old_flag, status='ok', numoracle=old_kill, nm_ratio='inf')])
    comparison = baseline.compare(row, verdict)
    assert comparison['reason'] == 'nondeterministic_kernel_output'
    assert comparison['subtype'] == 'mutant_verdict_changed'
    same = 'fail' if old_kill == '1' else 'pass'
    assert baseline.compare(row, same) is None


def test_missing_identical_still_strict_and_mutant_crash_change_is_recorded():
    row = row_fixture()
    baseline = baseline_fixture([dict(row, identical='1', status='ok', numoracle='0')])
    assert baseline.compare(dict(row, identical=None), 'pass')['reason'].startswith('missing or invalid')
    assert baseline.compare(row, None, 'crash')['subtype'] == 'mutant_verdict_changed'


@pytest.mark.parametrize('old_identical,kind,should_stop', [
    ('1', 'mutant', False), ('0', 'mutant', False), ('1', 'equivalent', True)])
def test_replay_changed_output_uses_real_checks_and_atomic_journal(tmp_path, old_identical, kind, should_stop):
    # Reproduce the control-flow failure using a deterministic injected output.
    # Do not rely on undefined memory to produce a particular GPU value.
    case = dict(library='liger', subject='swiglu', dtype='fp32', shape=(2,),
                shape_label='2', seed=0, data='gauss', phase='main', config='default', heldout=False)
    subj = SimpleNamespace(make_inputs=lambda *a: {'x': torch.ones(2, dtype=torch.float64)},
        numoracle_ref=lambda op, inp: {'Y': no.shadow(inp['x'])},
        load=lambda op, mutant: mutant,
        run_kernel=lambda mutant, op, inp: {'Y': inp['x'] + (1 if mutant else 0)})
    rows = [dict(base_row(case), variant='correct', kind='correct', identical='', status='ok', numoracle='0'),
            dict(base_row(case), variant='M6#0', kind=kind, identical=old_identical, status='ok', numoracle='0')]
    baseline = baseline_fixture(rows)
    journal = Journal(tmp_path, {'test': 'v2-control-flow'})
    args = (subj, case, [SimpleNamespace(name='M6#0', kind=kind)], {}, 'ablation',
            'cpu', tmp_path, baseline, [], journal)
    if should_stop:
        with pytest.raises(Stop, match='full verdict differs'):
            one_case(*args)
        assert not journal.done(case)
        assert (tmp_path/'FULL_MISMATCH.json').exists()
        return
    assert one_case(*args) == 1
    assert journal.done(case) and not (tmp_path/'FULL_MISMATCH.json').exists()
    full = [r for r in next(journal.records())['rows'] if r['setting'] == 'full' and r['kind'] == 'mutant'][0]
    assert full['verdict'] == 'fail' and full['archived_full_verdict'] == 'pass'
    assert full['baseline_comparison'] == 'nondeterministic_kernel_output'
    assert sum(r.get('baseline_comparison') == 'nondeterministic_kernel_output'
               for r in next(journal.records())['rows']) == 1
    metrics = summarize(tmp_path)
    assert all(m['mutants_n'] == m['mutants_killed'] == 1 for m in metrics)
    assert json.loads((tmp_path/'meta.json').read_text())['nondeterministic_kernel_output_count'] == 1


def test_shared_current_run_universe_and_resume_event_counts(tmp_path):
    rows = []
    for s in SETTINGS:
        for variant, identical in [('newly-effective', False), ('archived-only-now-identical', True)]:
            r = dict(row_fixture(identical=identical), variant=variant, heldout=True,
                     setting=s.name, status='ok', verdict='fail' if not identical else 'pass',
                     base_status='ok', base_verdict='pass')
            if variant == 'newly-effective' and s.name == 'delta-1e-12':
                r.update(status='unsupported_at_delta', verdict=None)
            if s.name == 'full':
                r.update(baseline_comparison='nondeterministic_kernel_output',
                         archived_identical=not identical, archived_full_verdict='pass')
            rows.append(r)
    j = Journal(tmp_path, {'source': 'same-run'})
    j.commit({'seed': 0}, rows, {}, {})
    for _ in range(2):
        metrics = summarize(tmp_path)
        assert all(m['mutants_n'] == 1 for m in metrics)
        assert all(m['mutants_killed'] == (0 if m['setting'] == 'delta-1e-12' else 1) for m in metrics)
        assert all(m['nondeterministic_kernel_output_count'] == 2 for m in metrics)
        meta = json.loads((tmp_path/'meta.json').read_text())
        assert meta['nondeterministic_kernel_output_count'] == 2  # neither 18 settings nor 4 subsets
        assert len(list(csv.DictReader(open(tmp_path/'nondeterministic_kernel_outputs.csv')))) == 2
        assert 'nondeterministic_kernel_output：2 次' in (tmp_path/'T10_summary.md').read_text()


@pytest.mark.parametrize('campaign_exit', [0, 1])
def test_read_only_token_keeps_drive_result_and_real_campaign_status(tmp_path, monkeypatch, capsys, campaign_exit):
    from experiments.t10 import colab
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (12, 0))
    monkeypatch.setattr(colab, 'prepare_baselines', lambda *a: None)
    def local_path(value):
        p = Path(value)
        return tmp_path/p.relative_to('/content') if p.is_relative_to('/content') else p
    monkeypatch.setattr(colab, 'Path', local_path)
    def calibrate(*args, **kwargs):
        (Path(kwargs['stdout'].name).parent/'step0.md').write_text('**acc_mode for tl.dot: rn**')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(colab.subprocess, 'run', calibrate)
    def process(command, **kwargs):
        assert command[command.index('--run-id')+1] == 't10-v2'
        out = Path(command[command.index('--out')+1])
        atomic_json(out/'meta.json', dict(status='complete' if campaign_exit == 0 else 'STOP'))
        return SimpleNamespace(returncode=campaign_exit, poll=lambda: campaign_exit)
    monkeypatch.setattr(colab.subprocess, 'Popen', process)
    def denied(*args):
        raise HTTPError('https://api.github.com', 403, 'forbidden', {}, None)
    monkeypatch.setattr(colab, 'push_zip', denied)
    args = ('ablation', 'liger', 't10-v2', 'a'*40, 'private/project', tmp_path/'drive', 'test-token')
    if campaign_exit:
        with pytest.raises(RuntimeError, match='Campaign exit=1'):
            colab.run(*args)
    else:
        out = colab.run(*args)
        assert json.loads((out/'meta.json').read_text())['status'] == 'complete'
    archives = list((tmp_path/'drive/results').glob('*.zip'))
    assert len(archives) == 1
    with zipfile.ZipFile(archives[0]) as z:
        delivery = json.loads(z.read('github_delivery.json'))
        assert delivery['status'] == 'warning' and delivery['http_status'] == 403
        assert json.loads(z.read('meta.json'))['status'] == ('complete' if campaign_exit == 0 else 'STOP')
    output = capsys.readouterr().out
    assert '结果 ZIP 已保存到 Drive' in output and 'test-token' not in output
