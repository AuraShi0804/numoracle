"""Impact of the third math audit's code changes on the references of the GPU experiments.

Builds every GPU-experiment reference (Liger, Unsloth, vLLM SSD, the seven historical cases; CPU inputs of the
campaigns' generators) with the numoracle code at ROOT and saves each output's certified bound and pre-store bound:

    git worktree add /tmp/old 92d6e44
    python -I experiments/audit3_reference_bounds.py /tmp/old old.pt
    python -I experiments/audit3_reference_bounds.py . new.pt
    python experiments/audit3_reference_bounds.py --compare old.pt new.pt
"""
import sys, os, json, importlib, itertools
if sys.argv[1] == '--compare':
    import torch, collections
    o, n = torch.load(sys.argv[2]), torch.load(sys.argv[3])
    agg = collections.defaultdict(lambda: [0, 0, 0.0])
    for k in o:
        a, b = o[k], n[k]
        g = agg['/'.join(k.split('/')[:2])]
        g[0] += 1; g[1] += int((a != b).sum())
        both = (a > 0) & torch.isfinite(a) & torch.isfinite(b)
        if both.any(): g[2] = max(g[2], float((b[both] / a[both]).max()) - 1)
    for k, (t, ch, inc) in sorted(agg.items()):
        print(f'{k:28s} tensors {t:3d}  elements changed {ch:7d}  max relative increase {inc:.4f}')
    sys.exit()
root, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, root); os.chdir(root)
os.environ['NUMORACLE_ACC_MODE'] = json.dumps(['rz', 16]); os.environ['NUMORACLE_GEMM_ACC_MODE'] = json.dumps(['rz', 16])
import torch
torch.set_num_threads(1)
no = importlib.import_module('numoracle.shadow'); ck = importlib.import_module('numoracle.check')
from experiments import liger_subjects as L, unsloth_subjects as U, vllm_ssd_subjects as V
from experiments.historical import subjects as H
res = {}
def record(tag, refs):
    N = sum(s.numel() for s in refs.values())
    for name, s in refs.items():
        res[f'{tag}/{name}'] = ck.certified_bound(s, N=N).clone()
        if s.pre is not None:
            res[f'{tag}/{name}/pre'] = ck.certified_bound(s.pre, N=N).clone()
for dt in ('bf16', 'fp16', 'fp32'):
    for op in L.SHAPES:
        sh = L.SHAPES[op][1]
        for kind in ('gauss', 'outlier'):
            inp = L.make_inputs(op, sh, dt, 3, kind, 'cpu')
            if op == 'cross_entropy':
                for red in ('mean', 'none'):
                    inp['reduction'] = red; record(f'liger/{op}/{dt}/{kind}/{red}', L.numoracle_ref(op, inp))
            else:
                record(f'liger/{op}/{dt}/{kind}', L.numoracle_ref(op, inp))
    for op in U.OPS:
        sh = U.SHAPES[op][1]
        inp = U.make_inputs(op, sh, dt, 3, 'gauss', 'cpu')
        if op == 'cross_entropy':
            for red in ('mean', 'none'):
                inp['reduction'] = red; record(f'unsloth/{op}/{dt}/{red}', U.REFS[op](inp))
        else:
            record(f'unsloth/{op}/{dt}', U.REFS[op](inp))
    ci = lambda cu, cs, total: (torch.arange(total // cs, dtype=torch.int32), torch.zeros(total // cs, dtype=torch.int32))
    for op in ('ssd', 'ssd_varlen'):
        try:
            inp = V.make_inputs(op, V.SHAPES[op][0], dt, 3, 'gauss', 'cpu', ci)
            record(f'vllm/{op}/{dt}', V.ref_ssd(op, inp))
        except Exception as e:
            print('vllm skip', op, dt, repr(e)[:120])
for case in ('liger1329', 'liger1498', 'liger986', 'liger92', 'unsloth10616', 'unsloth10617', 'liger1433'):
    seen = set()
    for spec in H.plans(case, quick=True):
        key = (spec['dtype'], spec['kind'], json.dumps({k: v for k, v in spec.items() if k not in ('seed', 'split')}, sort_keys=True))
        if key in seen or spec['split'] != 'eval': continue
        seen.add(key)
        try:
            inp = H.inputs(spec, device='cpu')
            modes = ['accuracy', 'parity'] if case in ('liger92', 'liger986') else ['accuracy']
            for m in modes:
                record(f"hist/{case}/{spec['dtype']}/{spec['kind']}/{key[2][:80]}/{m}", H.shadows(spec, inp, m))
        except Exception as e:
            print('hist skip', case, spec['kind'], repr(e)[:160])
torch.save(res, out)
print('saved', len(res))
