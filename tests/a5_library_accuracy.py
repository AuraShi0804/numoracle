"""CPU evidence for A5.10, using step-0's extreme sampler and error accounting.

Torch fp32 outputs are checked against both profile envelopes. This does not measure
Triton/libdevice GPU lowering; the updated GPU step 0 must still run on the target device.
"""
import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments import step0
from numoracle import formats as fm, shadow as no
from tests.test_acceptance import swiglu_tail_reports


def run(n=65536):
    g = torch.Generator().manual_seed(20261005)
    rows = []
    probes = []
    impl = dict(silu=F.silu, gelu_tanh=lambda x: F.gelu(x, approximate='tanh'), gelu_erf=F.gelu)
    for name, (f, _, _, domain) in no._UNARY.items():
        x = step0._math_inputs('lin:-100:100' if domain == 'all' else 'log:-60:60', n, g, 'cpu')
        y, exact = impl.get(name, f)(x), f(x.double())
        for profile in ('accurate', 'triton_fast'):
            rounded = profile == 'accurate' and name in no.CORRECTLY_ROUNDED
            B = fm.ulp(exact, 'fp32')/2 if rounded else step0._bound(name, profile, x.double())
            row = step0._accuracy_record('torch.'+name, profile, x, y, exact, B)
            eta = no.ETA_FTZ if profile == 'triton_fast' and name in no.FAST else fm.FP32.eta
            before = B if rounded else no._lib_point_bound(name, x.double(), profile, fm.FP32.u) + eta
            row['before_floor_max_ratio'] = step0._accuracy_record(name, profile, x, y, exact, before)['max_ratio']
            row['bound_kind'] = 'RN contract probe; torch.sqrt is not tl.math.sqrt_rn' if rounded else 'LIB plus floor'
            if rounded:
                import mpmath as mp
                mp.mp.dps = 100
                i = int(((y.double()-exact).abs()/B).argmax())
                precise = mp.sqrt(mp.mpf(float(x[i])))
                probes.append(dict(input=float(x[i]), torch_output=float(y[i]), exact_mp100=str(precise),
                                   correctly_rounded_output=float(fm.rn(torch.tensor(float(precise),dtype=torch.float64),'fp32')),
                                   half_ulp=float(B[i]), max_ratio=row['max_ratio'],
                                   above_half_ulp=int((((y.double()-exact).abs()/B)>1+1e-9).sum()), n=x.numel()))
            rows.append(row)
    a = torch.tensor([2.**-126, -2.**-126, 2.**-100, -2.**-100, 1., -1.], dtype=torch.float32)
    b = torch.full_like(a, 100.)
    exact = a.double()/b.double()
    B = 4*fm.FP32.u*exact.abs()+no._lib_abs_floor('div','triton_fast')
    row = step0._accuracy_record('torch.div', 'triton_fast', a, a/b, exact, B)
    row.update(before_floor_max_ratio=step0._accuracy_record('div','triton_fast',a,a/b,exact,
               4*fm.FP32.u*exact.abs()+no.ETA_FTZ)['max_ratio'], bound_kind='LIB plus floor')
    rows.append(row)
    return rows, probes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='results/A5_library_accuracy.csv')
    args = p.parse_args()
    rows, probes = run()
    out = Path(args.out)
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n'); w.writeheader(); w.writerows(rows)
    with out.with_name('A5_sqrt_cpu_probe.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=probes[0], lineterminator='\n'); w.writeheader(); w.writerows(probes)
    tail = []
    for name, r in swiglu_tail_reports.__wrapped__().items():
        tail.append(dict(implementation=name,seed=20261005,N=256,certified=r['certified']['verdict'],
                         statistical=r['statistical']['verdict'],ratio=r['ratio'],Z=r['Z']))
    with out.with_name('A5_seeded_tail_witness.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=tail[0], lineterminator='\n'); w.writeheader(); w.writerows(tail)
    library_rows = [r for r in rows if r['bound_kind'] == 'LIB plus floor']
    print(f'{len(library_rows)} CPU implementation/LIB profile rows; max ratio {max(r["max_ratio"] for r in library_rows):.9g}')
    print('Separate CPU sqrt RN contract probe (not a LIB path):', probes)
    print('Seeded tail:', [(r['implementation'],r['certified'],r['statistical']) for r in tail])
    assert all(r['max_ratio'] <= 1+1e-9 for r in library_rows), 'CPU LIB profile witness: report, do not tune the formula'
    assert all(r['certified'] == r['statistical'] == 'pass' for r in tail)


if __name__ == '__main__':
    main()
