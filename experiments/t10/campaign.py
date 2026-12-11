"""T10 campaign orchestration around the final subject adapters and mutant generator."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.mutation import make_subject
from experiments.oracles import evaluate, bits_equal
from experiments.provenance import source_provenance
from experiments.t10.baseline import Baseline, REGRESSION_PROTOCOL, policy_flags, freeze_policies
from experiments.t10.checks import SETTINGS, build_refs, context, check_outputs, write_witness
from experiments.t10.storage import Journal, atomic_json
from experiments.t10.stress import shifted_inputs, FAMILIES

LIBRARIES = ('liger', 'unsloth', 'vllm_ssd')
TINY = dict(rms_norm=(4, 17), layer_norm=(4, 17), rms_layernorm=(4, 17),
            swiglu=(4, 17), geglu=(4, 17), cross_entropy=(4, 17), rope=(1, 4, 2, 1, 8),
            ssd=(1, 8, 2, 4, 1, 4, 4), ssd_varlen=(4, 2, 4, 1, 4, (4, 4)))


class Stop(RuntimeError):
    pass


def subject(library, device):
    args = SimpleNamespace(liger_dir='third_party/Liger-Kernel', vllm_dir='third_party',
        unsloth_dir='third_party/unsloth_d68515af', ce_reductions='mean,none', device=device)
    return make_subject(library, args)


def shape_label(subj, op, shape):
    return subj.shape_label(op, shape) if hasattr(subj, 'shape_label') else 'x'.join(map(str, shape))


def plan(subj, mode, part, tiny=False, seed_count=20, shape_count=4):
    """Seeds/shapes are a deterministic prefix, never chosen by observed verdict."""
    result = []
    phases = ('main', 'degen') if mode == 'ablation' else (part,)
    for phase in phases:
        ops = list(subj.degen_ops) if phase == 'degen' else list(subj.ops)
        for seed in range(1 if tiny else min(seed_count, 10) if phase == 'degen' else seed_count):
            family = ('degen' if phase == 'degen' else subj.kinds[seed % len(subj.kinds)]) if mode == 'ablation' else phase
            for op in ops:
                for dt in (('fp32',) if tiny else ('bf16', 'fp16', 'fp32')):
                    shapes = [TINY[op]] if tiny else subj.shapes[op][:shape_count]
                    for i, shp in enumerate(shapes):
                        configs = subj.configurations(op) if hasattr(subj, 'configurations') else ('default',)
                        for config in configs:
                            shape = subj.configured_shape(op, shp, config) if hasattr(subj, 'configured_shape') else shp
                            result.append(dict(library=subj.name, subject=op, dtype=dt, seed=seed, data=family,
                                phase=phase if mode == 'ablation' else 'stress', config=config, shape=shape,
                                shape_label=shape_label(subj, op, shape), shape_index=i,
                                heldout=mode == 'ablation' and phase == 'main' and family != 'gauss' and i != 0))
    return result


def lib_tolerance(subj, case):
    op, dt, shape, config = (case[k] for k in ('subject', 'dtype', 'shape', 'config'))
    if hasattr(subj, 'lib_tol_for_config'):
        return {dt: subj.lib_tol_for_config(op, dt, shape, config)}
    if hasattr(subj, 'lib_tol_for'):
        return {dt: subj.lib_tol_for(op, dt, shape)}
    return subj.lib_tol().get(op, {})


def base_row(case):
    return dict(library=case['library'], subject=case['subject'], dtype=case['dtype'],
                shape=case['shape_label'], seed=case['seed'], data=case['data'], phase=case['phase'],
                config=case['config'], heldout=case['heldout'])


def one_case(subj, case, variants, modules, mode, device, root, baseline, policies, journal):
    op, dt, seed, shape, config = (case[k] for k in ('subject', 'dtype', 'seed', 'shape', 'config'))
    settings = SETTINGS if mode == 'ablation' else SETTINGS[:1]
    adjustments = {}
    if mode == 'stress':
        with context(SETTINGS[0]):
            inputs, full, adjustments = shifted_inputs(subj, op, shape, dt, seed, case['data'], device, config)
        refs = {'full': full}
    else:
        inputs = subj.make_inputs(op, shape, dt, seed, case['data'], device)
        if hasattr(subj, 'configure_inputs'):
            subj.configure_inputs(op, inputs, config)
        refs = build_refs(subj, op, inputs, settings)
    tref = subj.torch_ref(op, inputs) if mode == 'stress' else None
    rows, ratios, correct, correct_reports = [], {}, None, {}
    try:
        for mutant in [None]+variants:
            row = base_row(case)
            row.update(variant='correct' if mutant is None else mutant.name,
                       kind='correct' if mutant is None else mutant.kind)
            key = (op, row['variant'])
            try:
                if key not in modules:
                    modules[key] = subj.load(op, mutant)
                outputs = {k: v.detach().clone() for k, v in subj.run_kernel(modules[key], op, inputs).items()}
                if device == 'cuda':
                    torch.cuda.synchronize()
            except Exception as exc:
                rows.append(dict(row, setting='full', status='crash', verdict=None, error=str(exc)[:300]))
                if baseline is not None and mode == 'ablation':
                    difference = baseline.compare(row, None, 'crash')
                    if difference and difference['reason'] == 'nondeterministic_kernel_output':
                        rows[-1].update(baseline_comparison=difference['reason'],
                                        archived_identical=difference.get('archived_identical'),
                                        archived_full_verdict=difference.get('archived_full_verdict'))
                        print('[T10] nondeterministic_kernel_output (crash):', op, dt, row['variant'], flush=True)
                    elif difference:
                        atomic_json(root/'FULL_MISMATCH.json', difference)
                        raise Stop('full status differs from final run; see FULL_MISMATCH.json') from exc
                if mutant is None or mutant.kind == 'equivalent':
                    raise Stop('correct/variant kernel crashed; see checkpoint') from exc
                continue
            if mutant is None:
                correct = outputs
            row['identical'] = None if mutant is None else all(bits_equal(outputs[k], correct[k]) for k in correct)
            for setting in settings:
                # Authorized budget reduction: variants use full and naive only.
                if row['kind'] == 'equivalent' and setting.name not in ('full', 'A-naive'):
                    continue
                report = check_outputs(outputs, refs[setting.name], setting)
                record = dict(row, setting=setting.name, delta=setting.delta, status=report['status'],
                              verdict=report['verdict'], ratio=report.get('ratio'),
                              N=report['N'], M=report['M'])
                if mutant is None:
                    correct_reports[setting.name] = report
                record['base_verdict'] = correct_reports[setting.name]['verdict']
                record['base_status'] = correct_reports[setting.name]['status']
                rows.append(record)
                if setting.name == 'full' and baseline is not None and mode == 'ablation':
                    difference = baseline.compare(row, report['verdict'])
                    if difference and difference['reason'] == 'nondeterministic_kernel_output':
                        record.update(baseline_comparison=difference['reason'],
                                      archived_identical=difference['archived_identical'],
                                      archived_full_verdict=difference['archived_full_verdict'])
                        record['baseline_subtype'] = difference.get('subtype')
                        print('[T10] nondeterministic_kernel_output:', difference.get('subtype'), op, dt,
                              case['shape_label'], 'seed='+str(seed), row['variant'],
                              difference['archived_identical'], '->', row['identical'],
                              difference.get('archived_full_verdict'), '->', report['verdict'], flush=True)
                    elif difference:
                        atomic_json(root/'FULL_MISMATCH.json', difference)
                        raise Stop('full verdict differs from stored final run; see FULL_MISMATCH.json')
                if report['status'] == 'ok' and report['verdict'] == 'fail' and setting.sound and row['kind'] in ('correct', 'equivalent'):
                    write_witness(root, record, inputs, outputs, refs[setting.name], setting, report)
                    raise Stop('COUNTEREXAMPLE_3: sound configuration rejected a correct kernel/variant')
                if mutant is None and report['status'] == 'ok':
                    for name, B in report['bounds'].items():
                        F = correct_reports['full']['bounds'][name]
                        # Exact zero/zero is equal bounds; positive/zero is infinity.
                        q = torch.where(F > 0, B/F, torch.where(B == 0, torch.ones_like(B), torch.full_like(B, float('inf'))))
                        ratios[setting.name+'::'+name] = q.detach().cpu().numpy().ravel()
            if mode == 'stress':
                flags, details = evaluate(dt, subj.reduction_length(op, shape), outputs, tref, refs['full'], lib_tolerance(subj, case))
                tuned, tuned_audit = policy_flags(policies, row, outputs, tref, refs['full'], with_audit=True)
                flags.update(tuned)
                for name, flag in flags.items():
                    if name in ('numoracle', 'numoracle-stat'):
                        continue
                    rows.append(dict(row, setting=name, status='unscored' if flag is None else 'ok',
                                     verdict=None if flag is None else 'fail' if flag else 'pass'))
                    if name in tuned_audit:
                        rows[-1]['audit'] = tuned_audit[name]
                    # Each baseline false alarm keeps a worst-element audit.
                    if flag and name in details[next(iter(details))]:
                        for output, det in details.items():
                            item = det.get(name)
                            if item is not None and not item[0]:
                                idx = item[1]
                                rows[-1].setdefault('audit', []).append(dict(output=output, flat_index=idx,
                                    kernel=float(outputs[output].flatten()[idx]),
                                    torch_ref=float(tref[output].flatten()[idx]),
                                    exact=float(refs['full'][output].v.flatten()[idx]), score=item[2]))
    finally:
        # Failed cases are preserved but not marked complete, so a STOP cannot be
        # bypassed by resuming; only a clean case gets a journal completion marker.
        if __import__('sys').exc_info()[0] is not None:
            atomic_json(root/'last_failed_case.json', dict(case=case, rows=rows, adjustments=adjustments))
    journal.commit(case, rows, ratios, adjustments)
    return sum(r.get('baseline_comparison') == 'nondeterministic_kernel_output' for r in rows)


def main(argv=None):
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--mode', choices=['ablation', 'stress'], required=True)
    ap.add_argument('--part', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--run-id', default='t10-v2')
    ap.add_argument('--baseline-root', default='results/final_runs')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--budget-min', type=float, default=270)
    ap.add_argument('--seed-count', type=int, default=20)
    ap.add_argument('--shape-count', type=int, default=4)
    ap.add_argument('--acc-mode', default=None, help='JSON accumulator mode from the existing step-0 calibration')
    args = ap.parse_args(argv)
    if args.device != 'cuda' and not args.tiny:
        ap.error('CPU execution is smoke-only; use --tiny')
    if args.mode == 'ablation' and args.part not in LIBRARIES or args.mode == 'stress' and args.part not in FAMILIES:
        ap.error('ablation PART=liger/unsloth/vllm_ssd; stress PART=S1/S2/S3/S4')
    if args.mode == 'stress' and args.seed_count != 20 and not args.tiny:
        ap.error('Stress requires 20 seeds; reduce shapes/variants instead')
    if args.acc_mode is not None:
        from experiments import vllm_ssd_subjects as vllm
        value = json.loads(args.acc_mode)
        vllm.ACC_MODE = tuple(value) if isinstance(value, list) else value
    if args.tiny:
        os.environ['TRITON_INTERPRET'] = '1'
        from experiments.vllm_loader import patch_interpreter_bf16
        patch_interpreter_bf16()
    root = Path(args.out); root.mkdir(parents=True, exist_ok=True)
    if any((root/p).exists() for p in ('COUNTEREXAMPLE_3.md', 'FULL_MISMATCH.json', 'STOP.json')):
        raise Stop('Previous STOP evidence exists. Reviewer diagnosis is required before another run.')
    started = time.monotonic()
    libraries = [args.part] if args.mode == 'ablation' else list(LIBRARIES)
    baselines = {} if args.tiny else {lib: Baseline(Path(args.baseline_root)/lib, lib) for lib in libraries}
    frozen = {} if args.tiny else {lib: freeze_policies(baselines[lib]) for lib in libraries} if args.mode == 'stress' else {}
    atomic_json(root/'frozen_policies.json', frozen)
    subjects = {lib: subject(lib, args.device) for lib in libraries}
    cases = [c for lib in libraries for c in plan(subjects[lib], args.mode, args.part, args.tiny, args.seed_count, args.shape_count)]
    provenance = source_provenance()
    export = Path(__file__).resolve().parents[2]/'ARTIFACT_SOURCE.txt'
    source = (export.read_text().strip() if export.is_file() else
              subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
    manifest = dict(source=source, math_sha256={k: v for k, v in provenance['source_sha256'].items() if k.startswith('numoracle/')},
                    mode=args.mode, part=args.part, tiny=args.tiny, cases=cases,
                    run_id=args.run_id, regression_protocol=REGRESSION_PROTOCOL,
                    acc_mode=args.acc_mode,
                    device=torch.cuda.get_device_name() if args.device == 'cuda' else 'cpu-interpreter',
                    torch=torch.__version__, triton=__import__('triton').__version__, python=platform.python_version(),
                    baselines={lib: hashlib.sha256((b.root/'runs.csv').read_bytes()).hexdigest() for lib, b in baselines.items()},
                    settings=[dict(name=s.name, flags=s.flags, delta=s.delta, rounded=s.rounded, sound=s.sound) for s in SETTINGS],
                    variant_policy='ablation: full+A-naive only; stress: equivalents on seeds 0,1 and first shape',
                    subsampling=dict(seed_prefix=args.seed_count, shape_prefix=args.shape_count, verdict_independent=True))
    journal = Journal(root, manifest)
    meta = dict(manifest_sha256=journal.digest, source_commit=source, device=manifest['device'],
                run_id=args.run_id, regression_protocol=REGRESSION_PROTOCOL,
                nondeterministic_kernel_output_count=sum(
                    r.get('baseline_comparison') == 'nondeterministic_kernel_output'
                    for record in journal.records() for r in record['rows']),
                source_provenance=provenance, planned=len(cases), completed=sum(journal.done(c) for c in cases),
                status='running', paper_eligible=False, settings=manifest['settings'],
                subsampling=manifest['subsampling'], variant_policy=manifest['variant_policy'],
                stress_definition='shift X/a/b/q/k; preserve auxiliary weights, gradients, angles and state-space coefficients',
                stress_adjustments_file='stress_adjustments.json',
                acc_mode=args.acc_mode,
                baseline_source='52e744ea026f027ca390e0f0efcf885ded8b3cad')
    if args.mode == 'ablation' and args.part == 'liger':
        meta['prior_run'] = dict(run_id='t10-v1', status='aborted', completed=18, planned=1920,
            source_commit='6f86b6567cc3013c245356880e00e63c2e71a0b2',
            archive='t10-v1_ablation_liger_G4_6f86b6567cc3_20261006T041357Z.zip',
            reason='overly_strict_regression_self_check',
            diagnosis_source='user/Claude report; original ZIP retained in Drive',
            detail='swiglu fp32 37x1000 seed 0 M6#0 changed identical flag; '
                   'uninitialized out-of-bounds mutant memory, not a numoracle counterexample')
    atomic_json(root/'meta.json', meta)
    def timeout(*_):
        raise TimeoutError('270-minute PART budget reached; completed cases retained; restart same PART/RUN_ID')
    old = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, max(.1, args.budget_min*60-(time.monotonic()-started)))
    modules = {lib: {} for lib in libraries}
    mutants = {lib: {op: subj.mutants(op, 3) for op in subj.ops} for lib, subj in subjects.items()}
    try:
        for i, case in enumerate(cases):
            if journal.done(case):
                continue
            lib, op = case['library'], case['subject']
            variants = [m for m in mutants[lib][op] if m.kind in ('mutant', 'equivalent')]
            if args.mode == 'stress':
                variants = [m for m in variants if m.kind == 'equivalent'] if case['seed'] < 2 and case['shape_index'] == 0 else []
            if args.tiny:
                variants = [m for m in variants if m.kind == 'equivalent'][:1]
            changed = one_case(subjects[lib], case, variants, modules[lib], args.mode, args.device,
                               root, baselines.get(lib), frozen.get(lib, []), journal)
            meta['nondeterministic_kernel_output_count'] += changed
            meta['completed'] = sum(journal.done(c) for c in cases)
            meta['wall_sec'] = time.monotonic()-started
            atomic_json(root/'meta.json', meta)
            print(f'[T10] {i+1}/{len(cases)} {lib}/{op} {case["dtype"]} {case["data"]} seed={case["seed"]}', flush=True)
        meta.update(status='complete', paper_eligible=not args.tiny)
    except TimeoutError as exc:
        meta.update(status='budget_checkpoint', reason=str(exc))
    except BaseException as exc:
        meta.update(status='STOP', reason=str(exc))
        atomic_json(root/'STOP.json', dict(reason=str(exc), case=case if 'case' in locals() else None))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old)
        meta['wall_sec'] = time.monotonic()-started
        atomic_json(root/'meta.json', meta)
        from experiments.t10.report import summarize
        summarize(root)
    return 0 if meta['status'] == 'complete' else 3


if __name__ == '__main__':
    raise SystemExit(main())
