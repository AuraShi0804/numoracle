"""Reproduce and decompose T8's largest pre-CE error/B_impl; CPU interpreter only."""
import argparse
import csv
import os
from pathlib import Path
from types import SimpleNamespace

from experiments.unsloth_subjects import Unsloth
from experiments.unsloth_loader import DEFAULT_ROOT, UNSLOTH_SHA
from numoracle.check import certified_bound, check_kernel
from numoracle import formats as fm


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='results/T8_rounding_diagnostic.csv')
    ap.add_argument('--unsloth-dir', default=DEFAULT_ROOT)
    args = ap.parse_args(argv)
    if os.environ.get('TRITON_INTERPRET') != '1':
        raise SystemExit('Run with TRITON_INTERPRET=1 before importing Triton.')
    u = Unsloth(SimpleNamespace(unsloth_dir=args.unsloth_dir))
    inp = u.make_inputs('rms_layernorm', (65, 127), 'bf16', 45, 'degen', 'cpu')
    refs = u.numoracle_ref('rms_layernorm', inp)
    outputs = u.run_kernel(u.load('rms_layernorm', None), 'rms_layernorm', inp)
    report = check_kernel({k: (outputs[k], s) for k, s in refs.items()})
    assert report['certified']['verdict'] == 'pass', report
    n = sum(o.numel() for o in outputs.values())
    s, o = refs['dX'], outputs['dX'].double()
    b, pre = certified_bound(s, N=n), s.pre
    error = (o - s.v).abs()
    flat = int((error / b).argmax())
    idx = (flat // s.shape[-1], flat % s.shape[-1])
    c = s.fmt.u * (pre.v.abs() + pre.E_hp()) + s.fmt.eta
    half_ulp = fm.ulp(pre.v, s.fmt) / 2
    row = dict(op='rms_layernorm_backward', output='dX', dtype='bf16', family='degen',
               seed=45, shape='65x127', index=str(idx), upstream=UNSLOTH_SHA, N_tot=n)
    row.update({k: float(v[idx]) for k, v in dict(o=o, v=s.v, error=error, B=s.bound(n),
        B_impl=b, ratio=error/b, D=s.D, pre_B=pre.bound(n), final_round_c=c,
        half_ulp=half_ulp, final_round_share=c/b, half_ulp_share=half_ulp/b,
        rn_v=fm.rn(pre.v, s.fmt)).items()})
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)
    print(row)
    # Diagnostic premise only; this does not change or tighten the oracle's bound.
    assert row['half_ulp_share'] > .95 and row['o'] == row['rn_v'], row


if __name__ == '__main__':
    main()
