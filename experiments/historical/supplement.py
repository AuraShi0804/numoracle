"""Reused v2.1 GPU parity diagnostics, called by the final historical CLI.

Do not change the HF parity specification to accept the kernel. Compare it with
the actual historical default (float offset) and an explicitly separate int-zero
configuration, recording which rounding path each agrees with.
"""
import gc
import torch
import numoracle
import numoracle.shadow as no
from . import subjects as sub
from .loaders import load_pair
from .runner import append_json,csv_write,input_hash


def kernel_with_offset(mod,version,inp,offset):
    x=inp['X'].detach().clone().requires_grad_()
    w=inp['W'].detach().clone().requires_grad_()
    args=[x,w,1e-6,offset]
    if version=='after':args.append('llama')
    y=mod.LigerRMSNormFunction.apply(*args)
    dx,dw=torch.autograd.grad(y,(x,w),inp['dY'].clone())
    return dict(Y=y.detach(),dX=dx.detach(),dW=dw.detach())


def rms_diagnostic(root,outdir,check_budget=lambda:None):
    mods=load_pair(root,'liger92')
    results=[]
    for dt in ('bf16','fp16'):
        for seed in (0,1):
            check_budget()
            spec=dict(case='liger92',dtype=dt,seed=seed,kind='gauss',shape=(615,123),gemma=False,split='diagnostic')
            inp=sub.inputs(spec)
            with no.options(fixed_inputs=False):shadow=sub.shadows(spec,inp,'parity')
            hf=sub.refs(spec,inp,mode='parity',same=True)
            variants={'HF_original_expression':hf}
            for version in ('before','after'):
                for offset in (0.0,0):
                    label=f'{version}_offset_{type(offset).__name__}'
                    variants[label]=kernel_with_offset(mods[version],version,inp,offset)
            x,w,dy=(inp[k].double() for k in ('X','W','dY'))
            r=torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
            m=dy*w
            def dx(mm):return r*(mm-x*r*(mm*x*r).mean(-1,keepdim=True))
            continuous=dx(m)
            hf_contract=dx(m.to(sub.DTYPES[dt]).double())
            for label,out in variants.items():
                with no.options(fixed_inputs=False):
                    kernel_report=numoracle.check_kernel({k:(out[k],v) for k,v in shadow.items()},delta=1e-6,fixed_inputs=False)
                    report=kernel_report['outputs']
                row=dict(dtype=dt,seed=seed,variant=label,input_sha256=input_hash(inp),
                     max_dx_error_to_HF=float((out['dX'].double()-hf['dX'].double()).abs().max()),
                     dx_disagree_elements_HF=int((out['dX']!=hf['dX']).sum()),
                     max_dx_error_to_fp64_rounded_m=float((out['dX'].double()-hf_contract).abs().max()),
                     max_dx_error_to_fp64_unrounded_m=float((out['dX'].double()-continuous).abs().max()),
                     parity_rejected=any(p['certified']['verdict']=='fail' for p in report.values()),
                     dX_ratio=report['dX']['ratio'],dX_Z=report['dX']['Z'])
                results.append(row)
                append_json(outdir/'rms92_parity_diagnostics.jsonl',dict(record=row,checks=report,
                    kernel_budget=kernel_report['certified']['details'],claim_role='specification_diagnostic_only'))
                print('RMS_DIAGNOSTIC',dt,seed,label,'rejected=',row['parity_rejected'],'dx ratio=',row['dX_ratio'],flush=True)
            # Full CPU copies allow subsequent analysis without rerunning this GPU input.
            torch.save(dict(spec=spec,inputs={k:v.cpu() for k,v in inp.items()},
                outputs={label:{k:v.cpu() for k,v in out.items()} for label,out in variants.items()}),
                outdir/f'rms92_raw_{dt}_seed{seed}.pt')
            del shadow,variants,inp
            gc.collect();torch.cuda.empty_cache()
    csv_write(outdir/'rms92_parity_diagnostics.csv',results)
    return results
