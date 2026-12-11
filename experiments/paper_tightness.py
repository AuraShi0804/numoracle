"""T7 CPU data: final mathematical/implemented tightness and RMSNorm backward tolerances.

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.paper_tightness
Uses the accepted A5 rules without modifying numoracle. All seeds and variants are retained.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

import torch

from experiments import liger_subjects as L
from experiments.counterexample import save_witness
from experiments.provenance import source_provenance
from numoracle.check import check_kernel, check_max, check_quantized, certified_bound
from tests import acceptance as A
from tests.emulations import chunked_sum


def csv_write(path, rows):
    path = Path(path)
    temp = path.with_name(path.name+'.tmp')
    with temp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        f.flush(); os.fsync(f.fileno())
    temp.replace(path)


def csv_append(path, rows):
    exists = Path(path).exists()
    with Path(path).open('a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if not exists: w.writeheader()
        w.writerows(rows)


def tensor_digest(*values):
    h = hashlib.sha256()
    for v in values:
        h.update(str((tuple(v.shape), v.dtype)).encode())
        h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def minimum_tied_tolerance(output, reference):
    """Smallest float64 t passing |o-r| <= t + t*|r| for these observed tensors."""
    error = (output.double() - reference.double()).abs()
    scale = reference.double().abs()
    if not bool(torch.isfinite(error).all() & torch.isfinite(scale).all()):
        raise ValueError('finite observations required')
    t = float((error / (1 + scale)).max())
    passes = lambda v: bool((error <= v + v*scale).all())
    while not passes(t):
        t = math.nextafter(t, math.inf)
    while t > 0 and passes(math.nextafter(t, 0.)):
        t = math.nextafter(t, 0.)
    return t


def metrics(output, s, n):
    b, bi = s.bound(N=n), certified_bound(s, N=n)
    error = (output.double() - s.v).abs()
    if not bool(torch.isfinite(b).all() & torch.isfinite(error).all()):
        raise ValueError('nonfinite correct-emulation measurement')
    ratio = torch.where(b > 0, error / b.clamp_min(1e-300), torch.where(error == 0, 0., math.inf))
    good = b > 0
    j = int(ratio.flatten().argmax())
    return dict(max_error_over_B=float(ratio.max()),
                max_error_over_B_impl=float((error/bi.clamp_min(1e-300)).max()),
                median_D_over_B=float((s.D[good]/b[good]).median()) if bool(good.any()) else 0.,
                D_share_at_worst=float((s.D/b.clamp_min(1e-300)).flatten()[j]),
                N_tot=n, elements=s.numel(), value_output_sha256=tensor_digest(s.v, output))


def validate(outputs, refs, context, outdir, inputs):
    rep = check_kernel({k: (o, refs[k]) for k, o in outputs.items()})
    if rep['certified']['verdict'] != 'pass':
        stem = save_witness(outdir.parent, context, inputs, outputs, refs)
        raise RuntimeError(f'STOP: correct emulation failed certification: {stem}')
    return rep


def acceptance_data(outdir, trials):
    rows = []
    pairs = {p+' bwd (da)': p+' bwd (db)' for p in ('geglu_tanh', 'swiglu')}
    for builder in A.BUILDERS:
        for t in range(trials):
            seed, family = 10000 + 97*t, A.KINDS[t % len(A.KINDS)]
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)  # Also seed the global Chi2 sampler used by t3.
                cases = builder(seed, family)
            by_name = {op: (s, variants) for op, s, variants in cases}
            for op, s, variants in cases:
                if op in pairs.values():
                    continue
                for variant, (kind, output, _) in variants.items():
                    if kind != 'correct':
                        continue
                    context = dict(builder=builder.__name__, trial=t, seed=seed, family=family, variant=variant)
                    quant_status = None
                    if isinstance(s, dict):
                        q, scale = output
                        qr = check_quantized(q, scale, s['codes'], s['scales'], s['z'])
                        # deq is a derived accuracy diagnostic, not an additional stored output.
                        refs, outputs, names = {'deq': s['deq']}, {'deq': q.double()*scale.double()}, {'deq': op}
                        quant_status = qr['certified']['verdict']
                        if quant_status != 'pass':
                            raise RuntimeError('STOP: correct quantized output failed; preserve T7 partial data')
                        rp = check_max(outputs['deq'], refs['deq'])
                        if rp['verdict'] != 'pass':
                            stem = save_witness(outdir.parent, context, {'generator_seed': seed}, outputs, refs)
                            raise RuntimeError(f'STOP: dequantized correct emulation: {stem}')
                        statuses = {'deq': qr['statistical']['verdict']}
                    else:
                        refs, outputs, names = {'output': s}, {'output': output}, {'output': op}
                        if op in pairs:
                            sb, vb = by_name[pairs[op]]
                            # Both joint variants use the common explicit db emulation; do not
                            # invent an autograd db measurement absent from the acceptance fixture.
                            db = next(v[1] for v in vb.values() if v[0] == 'correct')
                            refs, outputs, names = dict(da=s, db=sb), dict(da=output, db=db), dict(da=op, db=pairs[op])
                        rep = validate(outputs, refs, dict(op=op, **context), outdir, {'generator_seed': seed})
                        statuses = {k: r['statistical']['verdict'] for k, r in rep['outputs'].items()}
                    n = sum(v.numel() for v in outputs.values())
                    start = len(rows)
                    for name, o in outputs.items():
                        rows.append(dict(op=names[name], **context, output=name, certified='pass',
                                         statistical=statuses[name], quantized_certified=quant_status or 'n/a',
                                         **metrics(o, refs[name], n)))
                    csv_append(outdir/'tightness_runs.csv', rows[start:])
        print('T7', builder.__name__, trials, 'trials complete', flush=True)
    csv_write(outdir/'tightness_runs.csv', rows)
    with (outdir/'tightness_runs.csv').open() as f:
        assert sum(1 for _ in csv.DictReader(f)) == len(rows)
    return rows


def rms_emulate(inp, chunked=False):
    """Independent Liger Llama dataflow, including the low-dtype dW product."""
    dt = inp['X'].dtype
    x, w, dy = (inp[k].float() for k in ('X', 'W', 'dY'))
    n = x.shape[-1]
    reduce = (lambda a, dim: chunked_sum(a, dim, 128 if dim == -1 else 8)) if chunked else (
        lambda a, dim: a.sum(dim, keepdim=True))
    r = torch.rsqrt(reduce(x*x, -1)/n + L.f32(L.EPS_RMS))
    xn = (x*r).to(dt)
    y = xn*inp['W']
    m = dy*w
    inv_n = torch.tensor(1., dtype=torch.float32)/n
    a = ((((-inv_n*r)*r)*reduce(m*x, -1))*x)
    dx = (r*m + r*a).to(dt)
    p = (inp['dY']*xn).float()
    dw = reduce(p, 0).squeeze(0).to(dt)
    return dict(Y=y, dX=dx, dW=dw)


def figure_data(outdir, seeds):
    rows = []
    for family in (*L.KINDS, 'degen'):
        for shape in L.SHAPES['rms_norm']:
            for seed in range(seeds):
                inp = L.make_inputs('rms_norm', shape, 'bf16', seed, family, 'cpu')
                refs, same = L.ref_rms_norm(inp), L.torch_ref('rms_norm', inp)
                for chunked in (False, True):
                    context = dict(op='rms_norm', dtype='bf16', family=family, shape='x'.join(map(str, shape)),
                                   seed=seed, variant='chunked' if chunked else 'torch_sum')
                    outputs = rms_emulate(inp, chunked)
                    rep = validate(outputs, refs, context, outdir, inp)
                    for reference, truth in [('torch_same', same), ('float64', {k:s.v for k,s in refs.items()})]:
                        thresholds = {k: minimum_tied_tolerance(outputs[k], truth[k]) for k in ('dX', 'dW')}
                        rows.append(dict(**context, reference=reference, **thresholds, joint=max(thresholds.values()),
                            N_tot=rep['certified']['details']['N_tot'], certified='pass',
                            statistical='fail' if any(v['statistical']['verdict']=='fail' for v in rep['outputs'].values()) else
                            ('inconclusive' if any(v['statistical']['verdict']=='inconclusive' for v in rep['outputs'].values()) else 'pass'),
                            max_error_over_B_impl=max(metrics(outputs[k], refs[k], rep['certified']['details']['N_tot'])['max_error_over_B_impl'] for k in ('dX','dW')),
                            output_sha256=tensor_digest(outputs['dX'], outputs['dW'])))
                    csv_append(outdir/'figure1_runs.csv', rows[-2:])
        print('T7 Figure 1', family, 'complete', flush=True)
    csv_write(outdir/'figure1_runs.csv', rows)
    with (outdir/'figure1_runs.csv').open() as f:
        assert sum(1 for _ in csv.DictReader(f)) == len(rows)
    return rows


def summarize(outdir, rows, fig, trials, seeds, elapsed):
    groups = defaultdict(list)
    for r in rows: groups[r['op']].append(r)
    summary = [dict(op=op, observations=len(rr), trials=trials,
                    median_max_error_over_B=statistics.median(r['max_error_over_B'] for r in rr),
                    median_max_error_over_B_impl=statistics.median(r['max_error_over_B_impl'] for r in rr),
                    median_D_over_B=statistics.median(r['median_D_over_B'] for r in rr),
                    maximum_error_over_B_impl=max(r['max_error_over_B_impl'] for r in rr),
                    statistical_failures=sum(r['statistical']=='fail' for r in rr)) for op, rr in groups.items()]
    csv_write(outdir/'tightness.csv', summary)
    fs = []
    for ref in ('torch_same', 'float64'):
        for family in (*L.KINDS, 'degen'):
            rr = [r for r in fig if r['reference']==ref and r['family']==family]
            worst = max(rr, key=lambda r:r['joint'])
            fs.append(dict(reference=ref, family=family, calls=len(rr),
                **{k:max(r[k] for r in rr) for k in ('dX','dW','joint')},
                worst_shape=worst['shape'], worst_seed=worst['seed'], worst_variant=worst['variant']))
    csv_write(outdir/'figure1.csv', fs)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=(7.1, 3.8), layout='constrained')
    for i, ref in enumerate(('torch_same', 'float64')):
        vals = [r['joint'] for r in fs if r['reference']==ref]
        ax.bar([j+(i-.5)*.36 for j in range(4)], vals, width=.34,
               label='Torch same dtype' if i==0 else 'FP64 accuracy reference', color=('#2166ac','#b35806')[i])
    ax.set_xticks(range(4), ['Gaussian','Student t(3)','Outlier channels','Degenerate rows'])
    ax.set_yscale('log'); ax.set_ylabel('Minimum tied tolerance (atol = rtol)')
    ax.set_title('RMSNorm backward, bf16 — all observed correct emulations')
    ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True); ax.legend(frameon=False)
    f.savefig(outdir/'figure1.png', dpi=180); f.savefig(outdir/'figure1.pdf'); plt.close(f)
    stat_fail = sum(r['statistical']=='fail' for r in rows) + sum(r['statistical']=='fail' for r in fig)
    lines = [f'T7 紧度表已按合并 A5 后的规则生成，覆盖 21 个 reference 输出、每项 {trials} 个确定性种子试验。',
        f'正确仿真认证全部通过；统计诊断失败 {stat_fail} 条，统计结果逐调用保留、不跨 seed 合并。',
        '表中同时列出数学界 B 与实现界 B_impl 的紧度，D 占比为逐元素中位数再取试验中位数。',
        f'Figure 1 覆盖 RMSNorm bf16 反向的四类输入、四种形状、每类每形状 {seeds} 个 seed 和两种归约顺序。',
        '完整原始 CSV、容差表和图均附在 T7/；这是 CPU 数据，不能替代最终 G4/A100 实验。', '',
        '# T7 final CPU tightness and Figure 1', '',
        'Rules: accepted A5.1/A5.10 and 8N lambda, after the whole-output integration in f5ffcc1.',
        'No numoracle formula, component or check was edited. Metadata includes source hashes and parent commit.',
        f'Elapsed generation: {elapsed:.2f} s. Complete CPU gate: PENDING.', '',
        '## Definitions and reproducibility', '',
        f'Acceptance shapes/variants come unchanged from tests.acceptance. {trials} trials, seed 10000+97*t,',
        'gauss/t3/outlier/cancel cycled equally; local and global RNGs are seeded (the t3 Chi2 sampler uses global RNG).',
        'Only correct variants are included. Median max(|o-v|/B) is over per-output/per-variant trials;',
        'D/B is median over finite positive-bound elements, then median over those trials. No statistical evidence',
        'is pooled. Multiple variants sharing a seed are correlated and are not independent repetitions.',
        'SwiGLU/GEGLU backward da and db are checked together with one N_tot. The explicit db emulation is shared',
        'by both joint variants, including the autograd-da variant, and is counted twice descriptively.',
        'Other generic tensor expressions have one output. RMSNorm-FP8 uses the existing joint code/scale check;',
        'its table metric is the derived FP64 product codes*scale, checked against the dequantized accuracy bound.',
        'It is not a new stored kernel output. Both mathematical B and B_impl are reported separately.', '',
        'Figure 1 emulates Liger Llama RMSNorm, eps=1e-6, with fp32 or chunked fp32 reductions and the actual bf16',
        'intermediate dW product. All Y/dX/dW outputs are certified together; tolerance metrics use dX/dW only.',
        'The baseline criterion is |o-reference| <= t + t*|reference|. Each stored t is the smallest float64',
        'value satisfying that criterion for the observed tensors; the family value is its maximum over all',
        'shapes/seeds/variants. This is a finite observed-run threshold, not a population guarantee or a tuned',
        'held-out detector. Torch same-dtype HF autograd and FP64 accuracy references are shown separately.', '',
        '```bash', 'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.paper_tightness', '```', '',
        '## Tightness', '', '| reference output | n | median max error/B | median max error/B_impl | median D/B |',
        '|---|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['op']} | {r['observations']} | {r['median_max_error_over_B']:.9g} | {r['median_max_error_over_B_impl']:.9g} | {r['median_D_over_B']:.9g} |")
    lines += ['', '## Figure 1', '', '| reference | family | dX | dW | joint |', '|---|---|---:|---:|---:|']
    for r in fs:
        lines.append(f"| {r['reference']} | {r['family']} | {r['dX']:.9g} | {r['dW']:.9g} | {r['joint']:.9g} |")
    lines += ['', '![Figure 1](T7/figure1.png)', '',
        'Data: T7/tightness_runs.csv, T7/tightness.csv, T7/figure1_runs.csv, T7/figure1.csv.',
        'Original A4/A5 paired comparison remains in A5_bound_comparison.csv/md; this table uses 200 trials',
        'and reports the final accepted rules, not a newly changed mathematical model.']
    (outdir.parent/'T7_summary.md').write_text('\n'.join(lines)+'\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='results/T7')
    ap.add_argument('--trials', type=int, default=200)
    ap.add_argument('--figure-seeds', type=int, default=20)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    metadata = dict(parent_commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                    torch=torch.__version__, trials=args.trials, figure_seeds=args.figure_seeds,
                    **source_provenance())
    (out/'provenance.txt').write_text(json.dumps(metadata, indent=2)+'\n')
    rows = acceptance_data(out, args.trials)
    fig = figure_data(out, args.figure_seeds)
    summarize(out, rows, fig, args.trials, args.figure_seeds, time.monotonic()-started)
    print('T7 complete', len(rows), 'tightness rows;', len(fig), 'Figure 1 rows', flush=True)


if __name__ == '__main__':
    main()
