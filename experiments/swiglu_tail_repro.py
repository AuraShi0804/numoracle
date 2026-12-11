"""Minimal CPU witness for the accurate-profile SwiGLU tail failure; no rule changes."""
import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

import numoracle.shadow as no
from numoracle import refs as R
from numoracle.check import check
from tests.emulations import swiglu_bwd_liger


def run(out):
    rows = []
    # Fixed-input mode removes any dependence on A1 for this deterministic witness.
    with no.options(fixed_inputs=True, profile='accurate'):
        for value in (-80., -88.5, -89., -90., -100.):
            a = torch.tensor([value], dtype=torch.bfloat16)
            b = g = torch.ones_like(a)
            af = a.float().requires_grad_(True)
            (F.silu(af) * b.float() * g.float()).sum().backward()
            da, db = swiglu_bwd_liger(af.detach(), b.float(), g.float())
            sy = R.swiglu(no.shadow(a), no.shadow(b))
            sda, sdb = R.swiglu_bwd(no.shadow(a), no.shadow(b), no.shadow(g))
            cases = [('F.silu', F.silu(af.detach()), sy),
                     ('a*sigmoid(a)', af.detach() * torch.sigmoid(af.detach()), sy),
                     ('Liger da', da, sda), ('autograd da', af.grad, sda), ('Liger db', db, sdb)]
            for name, output, shadow in cases:
                output = output.to(torch.bfloat16).double()
                report = check(output, shadow)
                rows.append(dict(torch=torch.__version__, profile='accurate', fixed_inputs=True,
                                 a=value, b=1., g=1., implementation=name,
                                 output=float(output[0]), exact=float(shadow.v[0]),
                                 D=float(shadow.D[0]), bound=float(shadow.bound()[0]),
                                 ratio=report['ratio'], certified=report['certified']['verdict'],
                                 statistical=report['statistical']['verdict'],
                                 exp_minus_a_fp32=float(torch.exp(-af.detach())[0])))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} fixed-input diagnostic rows to {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/swiglu_tail_witness.csv'))
    run(parser.parse_args().out)
