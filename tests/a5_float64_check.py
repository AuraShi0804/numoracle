"""A5.6: replay every shipped reference at 100 digits on 20 random small instances.

Run: python -m tests.a5_float64_check --out results/A5_float64_check.md
The replay follows all floating-point operations used to evaluate v and the mathematical
bound. Input tensors/Python constants are exact binary values; target-format RN remains
part of the specification. This is evidence for the implementation allowance, not a proof
of the real-arithmetic rules, A1, profiles, or all shapes/depths.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import mpmath as mp
import torch
from numoracle import shadow as no, refs as R
from tests.a5_mp_replay import MPReplay, apply, array
from experiments.liger_subjects import ref_cross_entropy


def cases(seed):
    g=torch.Generator().manual_seed(seed)
    rand=lambda *shape:torch.randn(*shape,generator=g,dtype=torch.float64).bfloat16().double()
    a,b,grad=rand(2,32),rand(2,32),rand(2,32)
    w=1+.1*rand(32); bias=.1*rand(32)
    s=.5+torch.rand(2,generator=g,dtype=torch.float64)
    q,k,v=rand(1,2,4),rand(1,2,4),rand(1,2,4)
    cos=torch.cos(a);sin=torch.sin(a)
    target=torch.tensor([1,7])
    S=no.shadow
    registry = {
      'gemm':lambda:R.gemm(S(a),S(b.T)),
      'gemm_chunked':lambda:R.gemm(S(a),S(b.T),chunk=8,chunk_out='fp32'),
      'gemm_colscale':lambda:R.scaled_gemm(S(a),S(b.T),S(s)),
      'fp8_gemm_tensor_parity':lambda:R.scaled_gemm_fp8(S(a),S(b),'tensor',quantize=False),
      'fp8_gemm_row_parity':lambda:R.scaled_gemm_fp8(S(a),S(b),'row',quantize=False),
      'fp8_gemm_tensor_accuracy':lambda:R.scaled_gemm_fp8(S(a),S(b),'tensor'),
      'fp8_gemm_row_accuracy':lambda:R.scaled_gemm_fp8(S(a),S(b),'row'),
      'nvfp4_gemm_accuracy':lambda:R.nvfp4_gemm(S(a),S(b)),
      'mxfp4_gemm_accuracy':lambda:R.mxfp4_gemm(S(a),S(b)),
      'rmsnorm':lambda:R.rmsnorm(S(a),S(w)),
      'layernorm':lambda:R.layernorm(S(a),S(w),S(bias)),
      'rmsnorm_fp8_quant':lambda:R.rmsnorm_fp8_quant(S(a),S(w)),
      'softmax':lambda:R.softmax(S(a)),
      'attention':lambda:R.attention(S(q),S(k),S(v),.5),
      'gelu_tanh_composed':lambda:R.gelu_tanh_composed(S(a)),
      'geglu_tanh_fwd':lambda:R.geglu_tanh(S(a),S(b)),
      'geglu_tanh_bwd':lambda:R.geglu_tanh_bwd(S(a),S(b),S(grad)),
      'swiglu_fwd':lambda:R.swiglu(S(a),S(b)),
      'swiglu_bwd':lambda:R.swiglu_bwd(S(a),S(b),S(grad)),
      'cross_entropy_none':lambda:R.cross_entropy(S(a),target,reduction='none'),
      'cross_entropy_mean':lambda:R.cross_entropy(S(a),target,reduction='mean'),
      'rope':lambda:R.rope(S(a),S(cos),S(sin)),
      'cumsum':lambda:no.cumsum(S(a),-1),
      'semantic_cast_bf16':lambda:no.cast(no.add(S(a),.1,out='fp32'),'bf16',semantic=True),
    }
    # tests/test_ce_reduction.py also exercises the external Liger reference, including dX.
    for dtype in (torch.bfloat16,torch.float16,torch.float32):
        for reduction in ('mean','none'):
            inp=dict(X=a.to(dtype),target=target,reduction=reduction)
            registry[f'liger_ce_{dtype}_{reduction}']=lambda inp=inp:ref_cross_entropy(inp)
    return registry


def shadows(result):
    if isinstance(result,no.Shadow):return {'':result}
    if isinstance(result,tuple):return {f'/{i}':s for i,s in enumerate(result)}
    return {'/'+k:s for k,s in result.items() if isinstance(s,no.Shadow)}


def exact_bound(S,replay):
    W=np.zeros(tuple(S.shape),dtype=object)
    R2=np.zeros(tuple(S.shape),dtype=object)
    for c in S.comps.values(): W=W+replay.get(c.W)
    for group in no._groups(S.comps.values()):
        radius=np.zeros(tuple(S.shape),dtype=object)
        for c in group:radius=radius+apply(mp.sqrt,replay.get(c.P))
        R2=R2+radius**2
    lam=mp.sqrt(2*mp.log(mp.mpf(8)*max(1,S.numel())/mp.mpf('1e-6')))
    return replay.get(S.D)+ (W if S.fixed_inputs else apply(min,W,lam*apply(mp.sqrt,R2)))


def run(trials=20):
    mp.mp.dps=100
    rows={};ops=set()
    for t in range(trials):
        for name,fn in cases(51000+t).items():
            with MPReplay() as replay:
                result=fn()
                bounds={suffix:S.bound() for suffix,S in shadows(result).items()}
            ops |= replay.ops
            for suffix,S in shadows(result).items():
                vm=replay.get(S.v);bm=exact_bound(S,replay)
                v64=array(S.v.detach().numpy());b64=array(bounds[suffix].detach().numpy())
                allowance=mp.power(2,-15)*b64+mp.power(2,-40)*apply(abs,v64)
                vr=apply(lambda x,y,d:abs(x-y)/d if d>0 else mp.mpf(0) if x==y else mp.inf,v64,vm,allowance)
                br=apply(lambda x,y,d:abs(x-y)/d if d>0 else mp.mpf(0) if x==y else mp.inf,b64,bm,allowance)
                row=rows.setdefault(name+suffix,dict(instances=0,max_v_ratio=0.,max_B_ratio=0.))
                row['instances']+=1
                row['max_v_ratio']=max(row['max_v_ratio'],float(np.max(vr)))
                row['max_B_ratio']=max(row['max_B_ratio'],float(np.max(br)))
                if not all(np.isfinite([row['max_v_ratio'],row['max_B_ratio']])):
                    raise AssertionError((name,t,row))
        print(f'high precision {t+1}/{trials}',flush=True)
    return rows,sorted(ops)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/A5_float64_check.md');p.add_argument('--trials',type=int,default=20)
    args=p.parse_args();rows,ops=run(args.trials)
    passed=all(max(r['max_v_ratio'],r['max_B_ratio'])<=1e-3 for r in rows.values())
    lines=['# A5 float64 implementation check','',f'Result: {"PASS" if passed else "FAIL"}; mpmath 100 decimal digits; {args.trials} instances per row.',
      '', 'Both discrepancies are divided by 2^-15 B64 + 2^-40 abs(v64), element by element, then maximized over all elements and instances.',
      'B_exact recomputes the grouped radius and lambda at 100 digits. The arithmetic evaluation is replayed at 100 digits; it does not copy v/B from float64 results.',
      'Exact inputs are the binary input tensors and Python constants. Explicit low-precision casts remain target-format rounding operations.',
      'Small random CPU cases cover all shipped reference functions, backward outputs, both CE reductions, quantizer Shadows, chunked GEMM and cumsum.',
      'This checks evaluation error for these cases, not a theorem for every shape, depth, input or hardware math profile. It does not establish A1.',
      '', '| reference/output | instances | max v discrepancy / allowance | max B discrepancy / allowance |','|---|---:|---:|---:|']
    for name,r in rows.items():lines.append(f"| {name} | {r['instances']} | {r['max_v_ratio']:.9g} | {r['max_B_ratio']:.9g} |")
    lines+=['','## Replay coverage','',f'{len(ops)} ATen operation overloads; unsupported operations raise an error (no float64 fallback).','', '```text',*ops,'```','', '## Raw measurements','', '```json',json.dumps(rows,indent=2),'```']
    path=Path(args.out);path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(lines)+'\n')
    assert passed,'A5.6 validation threshold exceeded; report and do not alter the allowance'

if __name__=='__main__':main()
