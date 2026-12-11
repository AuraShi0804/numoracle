"""T10.5: CPU ablation of the calculus on deep references (GEMM, FP8/FP4, attention, ...).

python -m experiments.t10.cpu_ablation --trials 200 --out results/T10_cpu_ablation

Reuses the T7/acceptance emulations of correct kernels (different reduction orders). For each setting the
reference shadow is rebuilt under `options(**cfg)` from the same seed, so inputs and emulated outputs are
identical across settings. The same configuration remains active when evaluating bounds.
Reported per (op, setting): false alarms of the mathematical bound check
(|o - v| <= B), median and max of max|o-v|/B over trials, and the median over elements of B / B_full.
A-naive (independence assumed even when origins overlap) and A-nokeys (broadcast copies treated as
independent) are deliberately unsound; their false alarms are the expected result. A false alarm of a sound setting is a counterexample and stops the run.
The rounding-interval check is not part of this CPU study (the GPU ablation covers it).
"""
import argparse
import csv
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import contextlib

import torch

from numoracle import shadow as no
from numoracle.shadow import options
from numoracle.check import check_max
from experiments.paper_tightness import tensor_digest
from tests import acceptance as A

SETTINGS = {
    'full': ({}, True),
    'A-noq': (dict(quadrature=False), True),
    'A-noord': (dict(ordered_products=False), True),
    'A-worst': (dict(fixed_inputs=True), True),
    'A-naive': (dict(ablate_naive_independence=True), False),
    'A-nokeys': ('nokeys', False),
}

_ORIG_BCAST = no._bcast


def _bcast_without_keys(x, shape):
    """ABLATION ONLY - UNSOUND: broadcasting does not add the broadcast axes to component keys, so copies of one
    rounding error along a broadcast axis are treated as independent by later reductions."""
    shape = tuple(shape)
    off = len(shape) - x.ndim
    xs = (1,) * off + x.shape
    ex = lambda t: t.reshape(xs).expand(shape)
    comps = {}
    for k, c in x.comps.items():
        nk = frozenset(a + off for a in k)
        nc = c.map(ex).remap_axes(lambda a: a + off)
        nc.ctr = frozenset(a + off for a in c.ctr)
        no._put(comps, nk, nc)
    deff = x.deff if x.shape == shape else {}
    return ex(x.v), ex(x.D), comps, deff


@contextlib.contextmanager
def configured(cfg):
    if cfg == 'nokeys':
        no._bcast = _bcast_without_keys
        try:
            yield
        finally:
            no._bcast = _ORIG_BCAST
    else:
        with options(**cfg):
            yield


def build(builder, seed, family, cfg):
    with configured(cfg):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return builder(seed, family)


def correct_pairs(cases):
    """Yield (op, output_tensor, shadow) for every correct emulation."""
    for op, S, variants in cases:
        for vname, (kind, out, _) in variants.items():
            if kind != 'correct':
                continue
            if isinstance(S, dict):                      # rmsnorm_fp8_quant: dequantized accuracy output
                q, scale = out
                yield op + ' (deq)', vname, (q.double() * scale.double()), S['deq']
            else:
                yield op, vname, out.double(), S


def broadcast_case(cfg):
    """Section 4.4 example: 4096 ones times the bf16-rounded scalar 1 + 3*2^-9, summed in fp32."""
    with configured(cfg):
        s = no.cast(no.const(torch.tensor([1 + 3 * 2.0 ** -9], dtype=torch.float64)), 'bf16')
        x = no.expand(s, (4096,))
        ones = no.shadow(torch.ones(4096, dtype=torch.float64))
        y = no.sum(no.mul(x, ones, out=None), 0, keepdim=True, acc='fp32', out='fp32')
    # A correct implementation rounds the scalar to bf16 (1 + 2^-7) and adds it 4096 times exactly in fp32.
    out = torch.tensor([4096 * (1 + 2.0 ** -7)], dtype=torch.float64)
    return 'broadcast-then-reduce (Sec. 4.4)', 'correct', out, y


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=200)
    ap.add_argument('--out', default='results/T10_cpu_ablation')
    ap.add_argument('--builders', default='')
    ap.add_argument('--compare-archival-context', action='store_true',
                    help='also measure the same built references outside configured(), reproducing the old harness')
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    builders = [b for b in A.BUILDERS if not args.builders or b.__name__.strip('_') in args.builders.split(',')]
    rows, archival_rows = [], []
    t0 = time.time()
    (out / 'measurement_context.json').write_text(json.dumps(dict(
        active='build and bound evaluation both under the named setting',
        archival='same built references; bound evaluation after the setting context has exited',
        paired_archival=args.compare_archival_context,
        seed='10000 + 97 * trial', families=list(A.KINDS),
        trials_per_builder=args.trials, settings=SETTINGS,
        mathematical_metric='abs(output - shadow.v) <= shadow.bound(); no implementation allowance',
        certified_max_diagnostic='check_max; includes implementation allowance and finite-domain/good-event checks',
        rounding_interval_check=False), indent=2) + '\n')

    def measure(op, vname, o, S, setting, trial, family, Bfull, context):
        B = S.bound()
        err = (o - S.v).abs()
        ratio = torch.where(B > 0, err / B.clamp_min(1e-300), torch.where(err == 0, 0., math.inf))
        rel = torch.where(Bfull > 0, B / Bfull.clamp_min(1e-300), torch.ones_like(B))
        supported = torch.isfinite(S.v) & torch.isfinite(B)
        if S.no_finite_bound:
            supported = torch.zeros_like(supported)
        relative_supported = supported & torch.isfinite(Bfull)
        # Nonfinite references/bounds must not be silently counted as passes.
        ratio = torch.nan_to_num(ratio, nan=math.inf, posinf=math.inf)
        fa = bool(((ratio > 1) & supported).any())
        verdict = 'fail' if fa else ('pass' if bool(supported.all()) else 'inconclusive')
        try:
            diagnostic = check_max(o, S)
            certified_verdict = diagnostic['verdict']
            n_uncertified = diagnostic['details']['n_uncertified']
            g_valid = True
        except AssertionError:
            certified_verdict, n_uncertified, g_valid = 'inconclusive', S.numel(), False
        return dict(op=op, variant=vname, setting=setting, trial=trial, family=family,
                    seed=10000 + 97 * trial if family != 'fixed' else 'fixed', measurement_context=context,
                    value_output_sha256=tensor_digest(S.v, o),
                    max_ratio=float(ratio[supported].max()) if bool(supported.any()) else math.nan,
                    fa=int(fa), mathematical_verdict=verdict,
                    certified_max_verdict=certified_verdict, n_uncertified=n_uncertified, good_event_budget_valid=g_valid,
                    median_B_over_full=float(rel[relative_supported].median()) if bool(relative_supported.any()) else math.nan,
                    max_B_over_full=float(rel[relative_supported].max()) if bool(relative_supported.any()) else math.nan)

    def write_results(records, prefix=''):
        if not records:
            return
        keys = sorted({k for r in records for k in r})
        with (out / (prefix + 'runs.csv')).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(records)
        agg = defaultdict(list)
        for r in records:
            agg[(r['op'], r['setting'])].append(r)
        summ = []
        for (op, setting), rs in sorted(agg.items()):
            ratios = [r['max_ratio'] for r in rs if not math.isnan(r['max_ratio'])]
            relative_medians = [r['median_B_over_full'] for r in rs if not math.isnan(r['median_B_over_full'])]
            relative_maxima = [r['max_B_over_full'] for r in rs if not math.isnan(r['max_B_over_full'])]
            summ.append(dict(op=op, setting=setting, trials=len(rs), false_alarms=sum(r['fa'] for r in rs),
                             inconclusive=sum(r['mathematical_verdict'] == 'inconclusive' for r in rs),
                             certified_max_failures=sum(r['certified_max_verdict'] == 'fail' for r in rs),
                             certified_max_inconclusive=sum(r['certified_max_verdict'] == 'inconclusive' for r in rs),
                             supported_ratio_rows=len(ratios), supported_relative_bound_rows=len(relative_medians),
                             median_max_ratio=statistics.median(ratios) if ratios else math.nan,
                             max_max_ratio=max(ratios) if ratios else math.nan,
                             median_B_over_full=statistics.median(relative_medians) if relative_medians else math.nan,
                             max_B_over_full=max(relative_maxima) if relative_maxima else math.nan))
        with (out / (prefix + 'summary.csv')).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)

    for b in builders:
        tb = time.time()
        for t in range(args.trials):
            seed, family = 10_000 + 97 * t, A.KINDS[t % len(A.KINDS)]
            built = {name: list(correct_pairs(build(b, seed, family, cfg))) for name, (cfg, _) in SETTINGS.items()}
            full = {(op, v): S.bound() for op, v, _, S in built['full']}
            full_outputs = {(op, v): o for op, v, o, _ in built['full']}
            for name, (cfg, sound) in SETTINGS.items():
                for op, vname, o, S in built[name]:
                    assert torch.equal(o, full_outputs[(op, vname)]), 'setting changed the seeded emulated output'
                    with configured(cfg):
                        r = measure(op, vname, o, S, name, t, family, full[(op, vname)], 'active')
                    rows.append(r)
                    if args.compare_archival_context:
                        archival_rows.append(measure(op, vname, o, S, name, t, family,
                                                     full[(op, vname)], 'archival_outside'))
                    if sound and r['fa']:
                        write_results(rows)
                        write_results(archival_rows, 'archival_')
                        raise SystemExit(f'STOP COUNTEREXAMPLE: sound setting {name} rejected correct {op} {vname} '
                                         f'trial {t} ratio {r["max_ratio"]}')
        write_results(rows)
        write_results(archival_rows, 'archival_')
        print(f'[T10.5] {b.__name__}: {args.trials} trials in {time.time() - tb:.0f}s', flush=True)
    Bfull = broadcast_case({})[3].bound()
    for name, (cfg, sound) in SETTINGS.items():
        op, vname, o, S = broadcast_case(cfg)
        with configured(cfg):
            r = measure(op, vname, o, S, name, 0, 'fixed', Bfull, 'active')
            r['bound'] = float(S.bound().max()); r['error'] = float((o - S.v).abs().max())
        rows.append(r)
        if args.compare_archival_context:
            r_old = measure(op, vname, o, S, name, 0, 'fixed', Bfull, 'archival_outside')
            r_old['bound'] = float(S.bound().max()); r_old['error'] = r['error']
            archival_rows.append(r_old)
        if sound and r['fa']:
            write_results(rows)
            write_results(archival_rows, 'archival_')
            raise SystemExit(f'STOP COUNTEREXAMPLE: sound setting {name} rejected broadcast case')

    write_results(rows)
    write_results(archival_rows, 'archival_')
    print(f'[T10.5] done in {time.time() - t0:.0f}s; {len(rows)} rows')


if __name__ == '__main__':
    main()
