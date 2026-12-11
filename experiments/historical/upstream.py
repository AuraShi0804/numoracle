"""Historical assertions on benchmark inputs, plus original-body native test replay.

An assertion replay on benchmark inputs is not labelled an upstream test-suite run.
Native replay uses original test function bodies and parameter values, with thin
model wrappers that call the original frozen autograd Functions.
"""
import ast
import gc
import math
from pathlib import Path
import traceback
import json
import subprocess
import sys
import tempfile
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest
from . import subjects as sub
from .loaders import load_liger,load_unsloth


def allclose(out,ref,atol,rtol):
    return all(bool(torch.isfinite(o).all()) and bool(torch.isclose(o.double(),ref[k].double(),atol=atol,rtol=rtol).all()) for k,o in out.items())


def worst_tolerance(out,ref,atol,rtol):
    worst=None
    for name,value in out.items():
        o,r=value.double().flatten(),ref[name].double().flatten()
        bound=atol+rtol*r.abs()
        margin=torch.nan_to_num((o-r).abs()-bound,nan=math.inf,posinf=math.inf)
        j=int(margin.argmax());score=float(margin[j])
        if worst is None or score>worst['margin']:
            worst=dict(output=name,flat_index=j,shape=list(value.shape),o=float(o[j]),reference=float(r[j]),
                       tolerance_bound=float(bound[j]),margin=score)
    return worst


def historical_tolerance(case,dtype,era='before'):
    if case=='liger1329':return {'bf16':(1e-8,.05),'fp32':(1e-8,1e-6)}.get(dtype)
    if case=='liger1498':return {'bf16':(.02,.02),'fp32':(1e-5,1e-5)}.get(dtype)
    if case=='liger1433':return {'bf16':(.005,.05),'fp32':(1e-5,5e-4)}.get(dtype)
    if case=='liger92':
        return ({'bf16':(5.,1e-5),'fp32':(1e-4,1e-6)} if era=='before' else
                {'bf16':(.2,.02),'fp16':(.2,.02),'fp32':(1e-4,1e-6)}).get(dtype)
    # GEGLU's historical tolerance was applied to a complete MLP, not these bare outputs.
    return None


def jsd_projection_reference(spec,inp):
    x,w=(inp[k].detach().clone().requires_grad_(True) for k in ('X','W'))
    lq=F.log_softmax((x.float()@w.float().T)/spec['temperature'],-1)
    lp=F.log_softmax((inp['T'].float()@inp['TW'].float().T)/spec['temperature'],-1)
    beta=spec['beta']
    if beta==0:li=lp.exp()*(lp-lq)
    elif beta==1:li=lq.exp()*(lq-lp)
    else:
        lm=torch.logaddexp(lp+math.log(beta),lq+math.log1p(-beta))
        li=beta*lp.exp()*(lp-lm)+(1-beta)*lq.exp()*(lq-lm)
    loss=li.sum()/x.shape[0]
    dx,dw=torch.autograd.grad(loss,(x,w))
    return dict(loss=loss.detach().reshape(1),dX=dx.detach(),dW=dw.detach())


def checks(spec,inp,out,same,projection_ref=None):
    case=spec['case'];result={};tolerance_audit={}
    for era in ('before','after'):
        tol=historical_tolerance(case,spec['dtype'],era)
        result['historical_'+era+'_tolerance']=None if tol is None else not allclose(out,same,*tol)
        if result['historical_'+era+'_tolerance']:
            tolerance_audit[era]=worst_tolerance(out,same,*tol)
    witness=None
    if case=='liger1329':
        x=inp['X'].float().detach().requires_grad_()
        loss=F.cross_entropy(x,inp['target'])
        g,=torch.autograd.grad(loss,x)
        ix=(torch.arange(x.shape[0],device=x.device),inp['target'])
        te=float((same['grad'][ix].double()-g[ix].double()).abs().max())
        ke=float((out['grad'][ix].double()-g[ix].double()).abs().max())
        bound=max(4*te,torch.finfo(inp['X'].dtype).tiny)
        witness=dict(fail=ke>bound,error=ke,threshold=bound,scope='PR1329 true-class gradient assertion')
    elif case=='liger1498' and spec['kind']=='half_ulp':
        witness=dict(fail=not bool((out['dX']==0).all()),scope='PR1498 exact-zero invariant',max_abs=float(out['dX'].abs().max()))
    elif case=='liger1433' and projection_ref is not None:
        err={k:float((out[k].float()-projection_ref[k].float()).abs().max()/projection_ref[k].float().abs().max().clamp_min(1e-12)) for k in ('dX','dW')}
        witness=dict(fail=any((not math.isfinite(v)) or v>=.01 for v in err.values()),errors=err,scope='PR1433 gradient relative-max assertion on smaller oracle shapes')
    elif case=='unsloth10616':
        ok=allclose({'loss':out['loss']},{'loss':same['loss']},1e-5,1e-5) and allclose({'grad':out['grad']},{'grad':same['grad']},1e-7,.01)
        witness=dict(fail=not ok,scope='PR10616 added loss/gradient assertions')
    elif case=='unsloth10617':
        ok=allclose({'Y':out['Y']},{'Y':same['Y']},.001,.01) and allclose({'dX':out['dX']},{'dX':same['dX']},.01,.02)
        witness=dict(fail=not ok,scope='PR10617 added output/gradient assertions')
    result['historical_regression']=None if witness is None else witness['fail']
    if witness is not None:
        witness['historical_tolerance_audit']=tolerance_audit
    elif tolerance_audit:
        witness=dict(historical_tolerance_audit=tolerance_audit)
    return result,witness


def import_defs(path,names,ns):
    """Execute original function/class bodies; omit pytest decorators and imports."""
    source=Path(path).read_text();lines=source.splitlines(True)
    nodes={getattr(n,'name',None):n for n in ast.parse(source).body}
    for name in names:
        n=nodes[name]
        text=''.join(lines[n.lineno-1:n.end_lineno])
        exec(compile(text,str(path),'exec'),ns)
    return ns


def native_namespace(root,case,version):
    mod=load_liger(root,case,version) if case.startswith('liger') else load_unsloth(root,case,version)
    ns=dict(torch=torch,nn=nn,F=F,pytest=pytest,math=math,Optional=Optional,device='cuda',
            CrossEntropyLoss=nn.CrossEntropyLoss,KLDivLoss=nn.KLDivLoss,
            supports_bfloat16=lambda:True)
    if case.startswith('liger'):
        # Execute the pinned upstream helper, including its mixed-dtype arithmetic
        # and reference orientation. torch.testing.assert_close is not equivalent.
        import_defs(Path(root)/case/'after/test/utils.py',['assert_verbose_allclose'],ns)
    if case=='liger1329':
        class CE(nn.Module):
            def __init__(self,reduction='mean',label_smoothing=0.,**kw):
                super().__init__();self.reduction=reduction;self.smoothing=label_smoothing
            def forward(self,x,target):
                return mod.LigerCrossEntropyFunction.apply(x,target,None,-100,0.,self.smoothing,self.reduction,None,False,False,False)[0]
        ns['LigerCrossEntropyLoss']=CE
    elif case=='liger1498':
        class LN(nn.Module):
            def __init__(self,n,eps=1e-6):
                super().__init__();self.weight=nn.Parameter(torch.ones(n));self.bias=nn.Parameter(torch.zeros(n));self.eps=eps
            def forward(self,x):return mod.LigerLayerNormFunction.apply(x,self.weight,self.bias,self.eps)
        ns['LigerLayerNorm']=LN
    elif case=='liger92':
        class RMS(nn.Module):
            def __init__(self,hidden_size,offset=0.,casting_mode='llama'):
                super().__init__();self.weight=nn.Parameter(torch.ones(hidden_size));self.offset=offset;self.mode=casting_mode
            def forward(self,x):
                args=[x,self.weight,1e-6,self.offset]
                if version=='after':args.append(self.mode)
                return mod.LigerRMSNormFunction.apply(*args)
        ns['LigerRMSNorm']=RMS
    elif case=='liger1433':
        class JSD(nn.Module):
            def __init__(self,jsd_beta=.5,temperature=1.,ignore_index=-100,**kw):
                super().__init__();self.beta=jsd_beta;self.temp=temperature;self.ignore=ignore_index
            def forward(self,x,w,t,tw,labels=None):
                return mod.LigerFusedLinearJSDFunction.apply(x,w,t,tw,labels,self.beta,self.ignore,self.temp,None,'nvidia-triton',None)
        ns['LigerFusedLinearJSD']=JSD
        jp=Path(root)/case/'after/test/transformers/test_jsd.py'
        import_defs(jp,['JSD'],ns);ns['TorchJSD']=ns['JSD']
        ns['_PROJECTION_LOGIT_STD']={0.:30.,.5:10.,1.:30.}
    elif case=='liger986':
        # Same bias-free HF MLP expression; original upstream test body provides shapes/weights/assertions.
        class MLP(nn.Module):
            def __init__(self,config,liger=False):
                super().__init__();self.liger=liger
                self.gate_proj=nn.Linear(1,1,bias=False);self.up_proj=nn.Linear(1,1,bias=False);self.down_proj=nn.Linear(1,1,bias=False)
            def forward(self,x):
                a,b=self.gate_proj(x),self.up_proj(x)
                h=mod.LigerGELUMulFunction.apply(a,b) if self.liger else F.gelu(a,approximate='tanh')*b
                return self.down_proj(h)
        ns['LlamaMLP']=lambda config:MLP(config,False)
        ns['LigerGEGLUMLP']=lambda config:MLP(config,True)
        ns['LLAMA_CONFIG']=None
    return ns


def native_jobs(case,quick=True):
    """Declared subset of ORIGINAL parameter values, never resized native tests."""
    dtypes=(torch.bfloat16,torch.float16)
    if case=='liger1329':
        for dt in dtypes:
            for smoothing in (0.,.1):
                for reduction in ('mean','sum'):
                    yield 'test_correctness_true_class_grad_confident_predictions',dict(dtype=dt,label_smoothing=smoothing,reduction=reduction),'added_regression'
        yield 'test_correctness',dict(B=3,T=423,V=32000,scalar=1.,dtype=torch.bfloat16,reduction='mean',atol=1e-8,rtol=.05),'preexisting_test'
    elif case=='liger1498':
        for bs,sl,hd in ((2,8,64),(1,1,1023),(1,1,1500)):
            yield 'test_liger_layer_norm',dict(batch_size=bs,seq_len=sl,hidden_size=hd,dtype=torch.bfloat16,atol=.02,rtol=.02),'preexisting_test'
    elif case=='liger1433':
        for dt in dtypes:
            for beta in (0.,.5,1.):
                # Original test itself records the FP16 beta=.5 skip.
                yield 'test_logits_projection_is_not_rounded_to_input_dtype',dict(dtype=dt,beta=beta),'added_regression'
        yield 'test_correctness',dict(B=4,T=423,H=167,V=1423,scalar=1.,dtype=torch.bfloat16,beta=.5,temperature=1.,atol=.005,rtol=.05),'preexisting_test'
    elif case=='liger986':
        for era,a in (('before',1e4),('after',.01)):
            yield 'test_correctness',dict(bsz=9,seq_len=41,hidden_size=341,intermediate_size=4231,dtype=torch.bfloat16,atol=a,rtol=.01),'preexisting_MLP_'+era+'_tolerance'
    elif case=='liger92':
        for gemma in (False,True):
            for era,dt,a,r in [('before',torch.bfloat16,5.,1e-5),('after',torch.bfloat16,.2,.02),('after',torch.float16,.2,.02)]:
                yield 'test_correctness',dict(bs=5,sl=123,hd=123,dtype=dt,atol=a,rtol=r,reference='GemmaRMSNorm' if gemma else 'LlamaRMSNorm',offset=float(gemma),casting_mode='gemma' if gemma else 'llama'),'preexisting_'+era+'_tolerance'
    elif case=='unsloth10616':
        for dt in (torch.float32,*dtypes):
            for v,c,off in [(32000,1.,0.),(65537,1.,0.),(256000,30.,-100.),(262208,30.,-100.),(32768,1.,0.),(32000,0.,0.),(65537,0.,0.)]:
                yield 'test_cross_entropy_softcap_padding',dict(dtype=dt,vocab_size=v,softcap=c,offset=off),'added_regression'
    else:
        for dt in (torch.float32,*dtypes):
            for g in (False,True):
                for layout in ('contiguous','columns','rows','expanded'):
                    yield 'test_rmsnorm_backward_gradient_layout',dict(gemma=g,layout=layout,dtype=dt),'added_regression'
                yield 'test_rmsnorm_forward_column_strided_input',dict(gemma=g,dtype=dt),'added_regression'
                for layout in ('contiguous','columns','expanded'):
                    yield 'test_rmsnorm_weight_layout',dict(gemma=g,layout=layout,dtype=dt),'added_regression'


def run_native(root,case,version,quick=True,isolate=True,only_index=None):
    ns=native_namespace(root,case,version)
    suffix={'liger1329':'test/transformers/test_cross_entropy.py','liger1498':'test/transformers/test_layer_norm.py',
      'liger1433':'test/transformers/test_fused_linear_jsd.py','liger986':'test/transformers/test_geglu.py',
      'liger92':'test/transformers/test_rms_norm.py','unsloth10616':'tests/test_cross_entropy_softcap_padding.py',
      'unsloth10617':'tests/test_rmsnorm_gradient_layout.py'}[case]
    p=Path(root)/case/'after'/suffix
    jobs=list(native_jobs(case,quick))
    names=list(dict.fromkeys(j[0] for j in jobs))
    if case=='liger1329':names=['_test_correctness_once']+names
    if case=='liger1433':names=['TorchLMHeadJSD','LigerLMHeadJSD','_float32_projection_reference']+names
    if case=='liger92':names=['LlamaRMSNorm','GemmaRMSNorm']+names
    import_defs(p,names,ns)
    for job_index,(fn,params,scope) in enumerate(jobs):
        if only_index is not None and job_index!=only_index:continue
        if isolate and case=='unsloth10617' and version=='before':
            with tempfile.TemporaryDirectory() as td:
                dst=Path(td)/'record.json'
                cmd=[sys.executable,'-m','experiments.historical.worker','native',str(root),str(job_index),str(dst)]
                try:
                    proc=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
                    if proc.returncode or not dst.exists():raise RuntimeError(proc.stderr[-4000:])
                    yield json.loads(dst.read_text())
                except Exception:
                    yield dict(case=case,version=version,test=fn,params={k:str(v) for k,v in params.items()},scope=scope,status='isolated_execution_error',error=traceback.format_exc())
            continue
        record=dict(case=case,version=version,test=fn,params={k:str(v) for k,v in params.items()},scope=scope,
                    test_source=str(p.relative_to(root)),status='pass')
        kw=params.copy()
        if isinstance(kw.get('reference'),str):kw['reference']=ns[kw['reference']]
        try:
            torch.manual_seed(0)
            ns[fn](**kw)
            torch.cuda.synchronize()
        except pytest.skip.Exception as e:record.update(status='skipped',reason=str(e))
        except AssertionError:record.update(status='fail',traceback=traceback.format_exc())
        except Exception:record.update(status='error',traceback=traceback.format_exc())
        yield record
        gc.collect();torch.cuda.empty_cache()
