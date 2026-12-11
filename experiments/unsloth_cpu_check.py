"""Replay real pinned Unsloth kernels in the CPU interpreter; stop at the first correct-kernel failure.

TRITON_INTERPRET=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.unsloth_cpu_check
This validates adapters/dataflow, not GPU LIB accuracy or GPU performance. It uses the existing
documented interpreter bf16/tanh shims. GPU step 0 remains mandatory in the notebook.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import traceback
from types import SimpleNamespace

import torch

from experiments import unsloth_subjects as U
from experiments.counterexample import save_witness
from experiments.oracles import evaluate, ORACLES, unravel
from numoracle.check import certified_bound

SHAPES = dict(rms_layernorm=(65, 127), swiglu=(4, 127), geglu=(4, 127),
              cross_entropy=(65, 127), rope=(1, 17, 4, 2, 48))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='results/T8_cpu')
    ap.add_argument('--unsloth-dir', default=U.UL.DEFAULT_ROOT)
    args = ap.parse_args(argv)
    if os.environ.get('TRITON_INTERPRET') != '1':
        raise SystemExit('Set TRITON_INTERPRET=1 before starting Python; no GPU substitute is allowed.')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    subj = U.Unsloth(SimpleNamespace(unsloth_dir=args.unsloth_dir))
    # Archive the complete catalog independently of quick-mode filtering.
    catalog = []
    for op in subj.ops:
        for m in subj.mutants(op, 3):
            catalog.append(dict(op=op, name=m.name, kind=m.kind, operator=m.operator,
                                kernel=m.kernel, line=m.line, description=m.desc))
    with (out/'mutants.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(catalog[0])); w.writeheader(); w.writerows(catalog)
    keys = ['op', 'dtype', 'family', 'seed', 'config', 'variant', 'output', 'certified', 'statistical', 'ratio', 'N_tot']
    audit_keys = ['op', 'dtype', 'family', 'seed', 'config', 'variant', 'output', 'oracle', 'index', 'o', 'torch_ref', 'v', 'B', 'score']
    rows, audit = [], []

    def save():
        for name, fields, data in [('checks.csv', keys, rows), ('audit.csv', audit_keys, audit)]:
            with (out/name).open('w') as f:
                w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(data)

    # Check actual wrappers, masked tails, all dtypes and all input families; degenerate RMS rows are mandatory.
    try:
        for op in subj.ops:
            mod = subj.load(op, None)
            for dtype in U.LS.DTYPES:
                for i, family in enumerate((*subj.kinds, 'degen') if op == 'rms_layernorm' else subj.kinds):
                    for config in subj.configurations(op):
                        seed = 42+i
                        inp = subj.make_inputs(op, SHAPES[op], dtype, seed, family, 'cpu')
                        subj.configure_inputs(op, inp, config)
                        refs, truth = subj.numoracle_ref(op, inp), subj.torch_ref(op, inp)
                        outputs = subj.run_kernel(mod, op, inp)
                        flags, details = evaluate(dtype, subj.reduction_length(op, SHAPES[op]), outputs, truth, refs,
                                                 {dtype: subj.lib_tol_for_config(op, dtype, SHAPES[op], config)})
                        context = dict(op=op, dtype=dtype, family=family, seed=seed, config=config, variant='correct')
                        for name, d in details.items():
                            nm = d['_nm']
                            rows.append(dict(**context, output=name, certified=nm['cert'], statistical=nm['stat'],
                                             ratio=nm['ratio'], N_tot=nm['N_tot']))
                            for oracle in ORACLES:
                                if d[oracle] is not None and not d[oracle][0]:
                                    idx = unravel(d[oracle][1], outputs[name].shape)
                                    audit.append(dict(**context, output=name, oracle=oracle, index=idx,
                                                      o=float(outputs[name][idx]), torch_ref=float(truth[name][idx]),
                                                      v=float(refs[name].v[idx]),
                                                      B=float(certified_bound(refs[name], N=nm['N_tot'])[idx]), score=d[oracle][2]))
                        save()
                        print(op, dtype, family, config, 'certified', not flags['numoracle'],
                              'max ratio', max(d['_nm']['ratio'] for d in details.values()), flush=True)
                        if flags['numoracle']:
                            stem = save_witness(out.parent, dict(**context, shape=SHAPES[op],
                                                upstream=U.UL.UNSLOTH_SHA, mode='CPU interpreter'), inp, outputs, refs)
                            raise RuntimeError(f'STOP: correct kernel exceeded certified checks; {stem}.md')
                        if flags['numoracle-stat']:
                            raise RuntimeError('STOP: statistical false alarm on correct CPU replay; see audit.csv')
    except BaseException:
        save()
        (out/'STOP.txt').write_text(traceback.format_exc())
        raise
    (out/'provenance.md').write_text(
        f'# T8 CPU interpreter evidence\n\nUpstream `{U.UL.UNSLOTH_SHA}`; torch `{torch.__version__}`.\n'
        'Every selected source file matches the recorded Git blob hash. No GPU measurement was made.\n'
        'All baseline false alarms, including partial library coverage, are retained in audit.csv.\n'
        'GPU LIB functions differ from the CPU tanh stand-in; notebook calibration remains required.\n')
    print(json.dumps(dict(output_rows=len(rows), calls=len({tuple(r[k] for k in ['op','dtype','family','seed','config']) for r in rows}),
                          max_ratio=max(r['ratio'] for r in rows), mutants=len(catalog), audit_rows=len(audit))), flush=True)


if __name__ == '__main__':
    main()
