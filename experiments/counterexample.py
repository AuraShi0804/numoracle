"""Persist a correct-kernel witness, then stop the affected campaign. Never alter a bound."""
import json
from pathlib import Path

import torch

from numoracle.check import certified_bound, check_kernel


class CampaignStop(BaseException):
    pass


def save_witness(out, row, inp, outs, refs):
    path = Path(out)
    number = 1
    while (path / f'COUNTEREXAMPLE_{number}.md').exists():
        number += 1
    stem = f'COUNTEREXAMPLE_{number}'
    details, tensors = [], {}
    kernel_report = check_kernel({name: (o.double(), refs[name]) for name, o in outs.items()})
    budget = kernel_report['certified']['details']
    for name, o in outs.items():
        s = refs[name]
        report = kernel_report['outputs'][name]
        if report['certified']['verdict'] == 'pass':
            continue
        bound = certified_bound(s, delta=budget['delta'], N=budget['N_tot'])
        ratio = (o.double()-s.v).abs() / bound.clamp_min(1e-300)
        i = int(torch.nan_to_num(ratio, nan=float('inf')).flatten().argmax())
        details.append(dict(output=name, flat_index=i, o=float(o.flatten()[i]), v=float(s.v.flatten()[i]),
                            B=float(bound.flatten()[i]), ratio=float(ratio.flatten()[i]),
                            D=float(s.D.flatten()[i]), Wt=float(s.Wt().flatten()[i]),
                            lambda_R=float((budget['lam']*s.R()).flatten()[i]), checks=report['certified']))
        tensors[name] = dict(output=o.detach().cpu(), v=s.v.cpu(), B=bound.cpu(), D=s.D.cpu(),
                             Wt=s.Wt().cpu(), lambda_R=(budget['lam']*s.R()).cpu())
    torch.save(dict(row=row, kernel_budget=budget, inputs={k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in inp.items()},
                    outputs=tensors), path / f'{stem}.pt')
    (path / f'{stem}.md').write_text(
        '# Correct-kernel certified failure: STOP pending audit\n\n'
        'This witness may be a kernel bug, reference precision-plan error, or a rule counterexample.\n'
        'No formula has been changed. Do not resume the affected campaign until the reviewer resolves it.\n\n'
        'All outputs use one check_kernel budget; B is the implemented certified bound B_impl.\n\n'
        f'Inputs and output tensors: `{stem}.pt`. Reproduce using the recorded instance and pinned subject commit.\n\n'
        '```json\n' + json.dumps(dict(instance=row, kernel_budget=budget, failures=details), indent=2) + '\n```\n')
    return stem
