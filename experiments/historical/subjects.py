"""Independent references, input plans and original-kernel adapters.

Only test wiring and reference programs live here. All uncertainty propagation
is delegated to the current repository numoracle; no legacy oracle is bundled.
"""
import math
import os
import torch
import torch.nn.functional as F
import numoracle.shadow as no
import importlib.util
from experiments import liger_subjects as current_liger

# The historical LN operator uses eps=1e-5. Give its helpers a private module
# namespace so importing these subjects cannot change the main Liger campaign.
_spec = importlib.util.spec_from_file_location(__name__+'._liger', current_liger.__file__)
old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(old)

# v1 historical LN stress used eps=1e-5. This is an operator input, not an
# oracle rule; native upstream tests separately retain their original eps=1e-6.
old.EPS_LN = 1e-5

DTYPES={'bf16':torch.bfloat16,'fp16':torch.float16,'fp32':torch.float32}
FAST,ACC='triton_fast','accurate'


def fmt(dtype): return {v:k for k,v in DTYPES.items()}[dtype]


def plans(case, quick=True):
    seeds=range(2 if quick else 20)
    configs={
      'liger1329':[('gauss',(128,4096),{}),('confident',(128,4096),{})],
      'liger1498':[('gauss',(13,1000),{}),('half_ulp',(1,1024),{}),('half_ulp',(3,1000),{})],
      'liger986':[('gauss',(64,1024),{}),('large',(17,1000),{})],
      'liger92':[(k,s,{'gemma':g}) for g in (False,True) for k,s in [('gauss',(615,123)),('large',(31,213))]],
      'unsloth10616':[(k,(3,v),{'cap':cap,'offset':off}) for k,v,cap,off in
          [('gauss',32000,1.,0.),('chunked',65537,1.,0.),('negative',256000,30.,-100.),
           ('power2_control',32768,1.,0.),('nocap_control',32000,0.,0.)]],
      'unsloth10617':[(k,(4,64),{'gemma':g}) for g in (False,True) for k in
          ('gauss','dy_columns','dy_rows','dy_expanded','x_columns','w_columns','w_expanded')],
      'liger1433':[(k,s,{'beta':beta,'temperature':1.,'std':std}) for beta in (0.,.5,1.)
          for k,s,std in [('gauss',(16,64,1024),1.),('high_logits',(9,96,1000),10. if beta==.5 else 30.)]],
    }[case]
    for dtype in ('bf16','fp16'):
        for kind,shape,extra in configs:
            if case=='liger1433' and dtype=='fp16' and extra['beta']==.5:
                # Upstream explicitly skips this combination; retain the exclusion.
                continue
            for seed in ([0] if kind=='half_ulp' else seeds):
                yield dict(case=case,dtype=dtype,kind=kind,shape=shape,seed=seed,split='eval',**extra)
        # Fair calibration: Gaussian only, first declared shape for each semantic variant.
        for kind,shape,extra in configs:
            if kind!='gauss': continue
            if case=='liger1433' and dtype=='fp16' and extra['beta']==.5: continue
            for seed in range(1000,1010):
                yield dict(case=case,dtype=dtype,kind=kind,shape=shape,seed=seed,split='calibration',**extra)


def inputs(spec, device='cuda'):
    case,shape=spec['case'],tuple(spec['shape'])
    dt=DTYPES[spec['dtype']]
    gen=torch.Generator(device=device).manual_seed(spec['seed'])
    rand=lambda s:torch.randn(s,device=device,generator=gen,dtype=torch.float32).to(dt)
    kind=spec['kind']
    if case=='liger986':
        return {k:(rand(shape)*(4 if kind=='large' else 1)).to(dt) for k in ('a','b','dc')}
    if case=='liger1433':
        bt,h,v=shape
        # Logit scale comes from the new upstream regression, dimensions are smaller.
        return dict(X=rand((bt,h)),W=(rand((v,h)).float()*spec['std']/math.sqrt(h)).to(dt),
                    T=rand((bt,h)),TW=(rand((v,h)).float()*spec['std']/math.sqrt(h)).to(dt))
    if case=='liger1329':
        # Byte-for-byte generation procedure from v1, including FP32 max before cast.
        x=torch.randn(shape,generator=gen,device=device,dtype=torch.float32)
        target=torch.randint(shape[-1],(shape[0],),generator=gen,device=device)
        if kind=='confident':x[torch.arange(shape[0],device=device),target]=x.max(-1).values+10.
        return dict(X=x.to(dt),target=target)
    if case=='unsloth10616':
        x=(rand(shape).float()+spec['offset']).to(dt)
        target=torch.tensor([0,shape[-1]-1,-100],device=device)
        return dict(X=x,target=target)
    x=rand(shape)
    if kind=='half_ulp':
        x=torch.ones(shape,dtype=dt,device=device)
        x[:,shape[-1]//2:]+=torch.finfo(dt).eps
        return dict(X=x,W=torch.ones(shape[-1],dtype=dt,device=device),
                    B=torch.zeros(shape[-1],dtype=dt,device=device),dY=torch.ones_like(x))
    if kind=='large':x=(x*8).to(dt)
    w=rand((shape[-1],))
    b=rand((shape[-1],)) if case=='liger1498' else None
    dy=rand(shape)
    # Preserve physical storage/strides: never clone these views before running the kernel.
    if kind=='x_columns':x=rand((shape[0],2*shape[1]))[:,::2]
    if kind=='w_columns':w=rand((2*shape[-1],))[::2]
    if kind=='w_expanded':w=rand((1,)).expand(shape[-1])
    if kind=='dy_columns':dy=rand((shape[0],2*shape[1]))[:,::2]
    if kind=='dy_rows':dy=rand((2*shape[0],shape[1]))[::2,:]
    if kind=='dy_expanded':dy=torch.ones((1,),dtype=dt,device=device).expand(shape)
    out=dict(X=x,W=w,dY=dy)
    if case=='liger1498':out['B']=b
    return out


def clone_layout(x):
    """Copy physical storage too: old unit-stride bugs also read the unused columns."""
    count=x.untyped_storage().nbytes()//x.element_size()
    physical=torch.as_strided(x.detach(),(count,),(1,),storage_offset=0).clone()
    return torch.as_strided(physical,x.shape,x.stride(),storage_offset=x.storage_offset())


def run_kernel(mod,version,spec,inp):
    case=spec['case']
    if case in ('liger1329','liger1498','liger986'):
        op={'liger1329':'cross_entropy','liger1498':'layer_norm','liger986':'geglu'}[case]
        return old.run_kernel(mod,op,inp)
    if case=='liger1433':
        w=inp['W'].detach().clone().requires_grad_(True)
        loss,dx,dw=mod.fused_linear_jsd_forward(inp['X'],w,inp['T'],inp['TW'],None,
            spec['beta'],-100,False,spec['temperature'],jsd_impl='nvidia-triton')
        return dict(loss=loss.reshape(1),dX=dx,dW=dw)
    x=clone_layout(inp['X']).detach().requires_grad_(True)
    if case=='unsloth10616':
        loss=mod.fast_cross_entropy_loss(x.unsqueeze(0),inp['target'].unsqueeze(0),spec['cap'])
        (dx,)=torch.autograd.grad(loss,x)
        return dict(loss=loss.detach().reshape(1),grad=dx.detach())
    w=clone_layout(inp['W']).detach().requires_grad_(case=='liger92')
    dy=clone_layout(inp['dY'])
    if case=='unsloth10617':
        y=mod.Fast_RMS_Layernorm.apply(x,w,1e-6,spec['gemma'])
        (dx,)=torch.autograd.grad(y,x,dy)
        return dict(Y=y.detach(),dX=dx.detach())
    args=[x,w,1e-6,float(spec['gemma'])]
    if version=='after':args.append('gemma' if spec['gemma'] else 'llama')
    y=mod.LigerRMSNormFunction.apply(*args)
    dx,dw=torch.autograd.grad(y,(x,w),dy)
    return dict(Y=y.detach(),dX=dx.detach(),dW=dw.detach())


def gelu_double(a):
    # Use the same declared FP32 constants, independent Torch evaluation.
    t=torch.tanh(old.C0*(a+old.C1*a*a*a))
    g=.5*a*(1+t)
    dg=.5*(1+t)+.5*a*(1-t*t)*old.C0*(1+old.K3*a*a)
    return g,dg


def refs(spec,inp,mode='accuracy',same=False):
    """Independent numerical values. Float64 parity has specified lowp roundings."""
    case=spec['case']
    dt=DTYPES[spec['dtype']]
    cv=lambda x:x.detach().clone() if same else x.detach().double().clone()
    if case in ('liger1329','liger1498') and same:
        return old.torch_ref('cross_entropy' if case=='liger1329' else 'layer_norm',inp)
    if case in ('liger1329','unsloth10616'):
        x=cv(inp['X']).requires_grad_(True)
        z=x
        if case=='unsloth10616':
            # This is how the PR's PyTorch same-input-precision reference computes CE.
            if same:z=x.float()
            if spec['cap']:z=spec['cap']*torch.tanh(z/spec['cap'])
        loss=F.cross_entropy(z,inp['target'],reduction='mean')
        (grad,)=torch.autograd.grad(loss,x)
        return dict(loss=loss.detach().reshape(1),grad=grad.detach())
    if case=='liger986':
        a,b,dc=(cv(inp[k]) for k in ('a','b','dc'))
        if same:
            a.requires_grad_();b.requires_grad_()
            c=F.gelu(a,approximate='tanh')*b
            da,db=torch.autograd.grad(c,(a,b),dc)
        else:
            g,dg=gelu_double(a)
            q=lambda t:t.to(dt).double() if mode=='parity' else t
            c=q(g)*b;db=dc*q(g);da=q(dc*b)*dg
        return {k:v.detach() for k,v in dict(c=c,da=da,db=db).items()}
    if case=='liger1498':
        x,w,b=(cv(inp[k]).requires_grad_(True) for k in ('X','W','B'))
        xc=x-x.mean(-1,keepdim=True)
        y=xc*torch.rsqrt(xc.square().mean(-1,keepdim=True)+old.EPS_LN)*w+b
        dx,dw,db=torch.autograd.grad(y,(x,w,b),inp['dY'].double())
        return {k:v.detach() for k,v in dict(Y=y,dX=dx,dW=dw,dB=db).items()}
    if case=='liger1433':
        x,w=(cv(inp[k]).requires_grad_(True) for k in ('X','W'))
        t,tw=cv(inp['T']),cv(inp['TW'])
        z,zt=x@w.T,t@tw.T
        # Historical developer reference cast AFTER a low-precision projection.
        if same:z,zt=z.float(),zt.float()
        lq=F.log_softmax(z/spec['temperature'],-1)
        lp=F.log_softmax(zt/spec['temperature'],-1)
        beta=spec['beta']
        if beta==0:li=lp.exp()*(lp-lq)
        elif beta==1:li=lq.exp()*(lq-lp)
        else:
            lm=torch.logaddexp(lp+math.log(beta),lq+math.log(1-beta))
            li=beta*lp.exp()*(lp-lm)+(1-beta)*lq.exp()*(lq-lm)
        loss=li.sum()/x.shape[0]
        if same:loss=loss.to(dt)  # historical TorchJSD(dtype=input dtype)
        dx,dw=torch.autograd.grad(loss,(x,w))
        return {k:v.detach() for k,v in dict(loss=loss.reshape(1),dX=dx,dW=dw).items()}
    # RMSNorm: HF Llama and Gemma rounding locations.
    x,w,dy=(cv(inp[k]) for k in ('X','W','dY'))
    gemma=spec['gemma']
    if same:
        x.requires_grad_();w.requires_grad_()
        if case=='liger92':
            # HF shares ONE FP32 cast between the two backward branches.
            # Repeating x.float() would round each branch separately before addition.
            h=x.float()
            xn=h*torch.rsqrt(h.square().mean(-1,keepdim=True)+1e-6)
        else:
            # Preserve the exact expression in Unsloth's own added regression test.
            xn=x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)
        y=(xn*(w.float()+1)).to(dt) if gemma else xn.to(dt)*w
        dx,dw=torch.autograd.grad(y,(x,w),dy)
    else:
        r=torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
        xn=x*r;we=w+int(gemma)
        q=lambda t:t.to(dt).double() if mode=='parity' and not gemma else t
        y=xn*we if gemma else q(xn)*we
        m=q(dy*we)
        dx=r*(m-xn*(m*xn).mean(-1,keepdim=True))
        dw=(dy*xn).sum(0) if gemma else q(dy*q(xn)).sum(0)
    out=dict(Y=y.detach(),dX=dx.detach())
    if case=='liger92':out['dW']=dw.detach()
    return out


def shadow_geglu(inp,mode):
    dt=fmt(inp['a'].dtype);sem=mode=='parity'
    a,b,dc=(no.shadow(inp[k]) for k in ('a','b','dc'))
    t,g=old._gelu_parts(a)
    qg=no.cast(g,dt,semantic=sem)
    c=no.mul(qg,b,dt)
    db=no.cast(no.mul(dc,qg,'fp32'),dt)
    term1=no.mul(.5,no.add(1.,t,'fp32'),'fp32')
    poly=no.mul(old.C0,no.add(1.,no.mul(no.mul(old.K3,a,'fp32'),a,'fp32'),'fp32'),'fp32')
    term2=no.mul(no.mul(no.mul(.5,a,'fp32'),no.sub(1.,no.mul(t,t,'fp32'),'fp32'),'fp32'),poly,'fp32')
    dc_b=no.cast(no.mul(dc,b,None),dt,semantic=sem)
    da=no.cast(no.mul(dc_b,no.add(term1,term2,'fp32'),'fp32'),dt)
    return dict(c=c,da=da,db=db)


def shadow_rms(spec,inp,mode):
    dt=spec['dtype'];n=inp['X'].shape[-1];gemma=spec['gemma']
    sem=mode=='parity'
    x,w,dy=(no.shadow(inp[k]) for k in ('X','W','dY'))
    ms=no.div(no.sum(no.mul(x,x,'fp32'),-1,True,acc='fp32',out=None),float(n),'fp32',lib=FAST)
    # Unsloth tl.math.rsqrt versus Liger libdevice.rsqrt.
    r=no.rsqrt(no.add(ms,old.f32(1e-6),'fp32'),'fp32',lib=FAST if spec['case']=='unsloth10617' else ACC)
    xn=no.mul(x,r,'fp32')
    we=no.add(w,1.,'fp32') if gemma else w
    qxn=xn if gemma else no.cast(xn,dt,semantic=sem)
    y=no.cast(no.mul(qxn,we,'fp32'),dt)
    if spec['case']=='unsloth10617':
        m=no.mul(dy,we,'fp32')
        s=no.sum(no.mul(m,xn,'fp32'),-1,True,acc='fp32',out=None)
        dx=no.cast(no.mul(no.div(r,float(n),'fp32',lib=FAST),
            no.sub(no.mul(float(n),m,'fp32'),no.mul(xn,s,'fp32'),'fp32'),'fp32'),dt)
        return dict(Y=y,dX=dx)
    m=no.mul(dy,we,'fp32') if gemma else no.cast(no.mul(dy,we,None),dt,semantic=sem)
    # Same grouping as the fixed Liger kernel, with HF semantic rounding points.
    invn=no.div(no.const(1.),no.const(float(n)),'fp32',lib=FAST)
    s=no.sum(no.mul(m,x,'fp32'),-1,True,acc='fp32',out=None)
    a=no.mul(no.mul(no.mul(no.mul(no.mul(invn,-1.,None),r,'fp32'),r,'fp32'),s,'fp32'),x,'fp32')
    dx=no.cast(no.add(no.mul(r,m,'fp32'),no.mul(r,a,'fp32'),'fp32'),dt)
    p=no.mul(dy,xn,'fp32') if gemma else no.cast(no.mul(dy,qxn,None),dt,semantic=sem)
    dw=no.cast(no.sum(p,0,acc='fp32',out=None),dt)
    return dict(Y=y,dX=dx,dW=dw)


def logsumexp_shadow(x,lib=FAST):
    m=no.max(x,-1,True)
    e=no.exp(no.sub(x,m,'fp32'),'fp32',lib=lib)
    return no.add(m,no.log(no.sum(e,-1,True,acc='fp32',out=None),'fp32',lib=lib),'fp32')


def shadow_unsloth_ce(spec,inp):
    x=no.shadow(inp['X']);dt=spec['dtype'];target=inp['target'];v=x.shape[-1]
    cap=spec['cap'];partial=None
    if cap:
        partial=no.tanh(no.div(x,cap,'fp32',lib=FAST),'fp32',lib=ACC)
        z=no.mul(cap,partial,'fp32')
    else:z=x
    if v>65536:
        lse=no.cat([logsumexp_shadow(no.getitem(z,(slice(None),slice(j,min(j+65536,v)))))
                   for j in range(0,v,65536)],-1)
        lse=logsumexp_shadow(lse,ACC)  # outer torch.logsumexp
    else:lse=logsumexp_shadow(z)
    n=float((target!=-100).sum())
    xy=no.gather(z,-1,target.clamp_min(0).view(-1,1))
    li=no.where((target!=-100).view(-1,1),no.sub(lse,xy,'fp32'),0.)
    loss=no.div(no.sum(no.reshape(li,(x.shape[0],)),0,acc='fp32',out='fp32'),n,'fp32',lib=ACC)
    p=no.exp(no.sub(z,lse,'fp32'),'fp32',lib=FAST)
    hot=torch.zeros_like(inp['X'],dtype=torch.bool)
    hot[torch.arange(x.shape[0],device=target.device),target.clamp_min(0)]=True
    grad=no.where(hot,no.sub(p,1.,'fp32'),p)
    if cap:grad=no.mul(grad,no.sub(1.,no.mul(partial,partial,'fp32'),'fp32'),'fp32')
    # dloss is generated by the torch FP32 mean and passed to the backward kernel.
    scale=no.div(no.const(1.),n,'fp32',lib=ACC)
    grad=no.cast(no.mul(scale,grad,'fp32'),dt)
    grad=no.where((target!=-100).view(-1,1),grad,0.)
    return dict(loss=no.reshape(loss,(1,)),grad=grad)


def _gemm(spec,a,b,**kw):
    """cuBLAS GEMM with bf16/fp16 operands runs on tensor cores: use the calibrated alignment model when colab_run
    supplies it (NUMORACLE_GEMM_ACC_MODE); fp32 GEMMs (TF32 disabled) keep round-to-nearest."""
    mode=os.environ.get('NUMORACLE_GEMM_ACC_MODE')
    if mode and spec['dtype'] in ('bf16','fp16'):
        import json
        m=json.loads(mode);m=tuple(m) if isinstance(m,list) else m
        with no.options(acc_mode=m):return no.matmul(a,b,**kw)
    return no.matmul(a,b,**kw)


def shadow_jsd(spec,inp):
    x,w,t,tw=(no.shadow(inp[k]) for k in ('X','W','T','TW'))
    bt,h=x.shape;v=w.shape[0];dt=spec['dtype'];beta=spec['beta'];temp=spec['temperature']
    cc=10*torch.cuda.get_device_capability(inp['X'].device)[0]+torch.cuda.get_device_capability(inp['X'].device)[1] if inp['X'].is_cuda else 0
    mem=16 if cc>100 else (8 if cc==100 else 1)
    inc=math.ceil(v/(mem*h));chunk=min(bt,1<<(math.ceil(bt/inc)-1).bit_length())
    loss=no.const(torch.zeros((),device=inp['X'].device,dtype=torch.float64))
    dw=no.const(torch.zeros_like(inp['W'],dtype=torch.float64));dxs=[]
    for j in range(0,bt,chunk):
        xc=no.getitem(x,(slice(j,min(j+chunk,bt)),slice(None)))
        tc=no.getitem(t,(slice(j,min(j+chunk,bt)),slice(None)))
        z=no.div(_gemm(spec,xc,no.transpose(w,0,1),out='fp32'),temp,'fp32',lib=ACC)
        zt=no.div(_gemm(spec,tc,no.transpose(tw,0,1),out='fp32'),temp,'fp32',lib=ACC)
        lq=no.sub(z,logsumexp_shadow(z,ACC),'fp32')
        lp=no.sub(zt,logsumexp_shadow(zt,ACC),'fp32')
        # These benchmark vocabularies are <=4096: one tile per row.
        if v>4096:raise ValueError('Full-oracle JSD scope is V<=4096; original large test runs separately.')
        if beta in (0.,1.):
            q=lp if beta==0 else lq
            qm=no.max(q,-1,True)
            prob=no.mul(no.exp(no.sub(q,qm,'fp32'),'fp32',lib=FAST),no.exp(qm,'fp32',lib=FAST),'fp32')
            li=no.mul(prob,no.sub(lp,lq,'fp32') if beta==0 else no.sub(lq,lp,'fp32'),'fp32')
            dl=no.mul(-1.,prob,'fp32') if beta==0 else no.add(li,prob,'fp32')
        else:
            mx=no.max(no.stack([lq,lp],0),0)
            mix=no.add(no.mul(beta,no.exp(no.sub(lp,mx,'fp32'),'fp32',lib=FAST),'fp32'),
                       no.mul(1-beta,no.exp(no.sub(lq,mx,'fp32'),'fp32',lib=FAST),'fp32'),'fp32')
            lm=no.add(mx,no.log(mix,'fp32',lib=FAST),'fp32')
            bp=no.mul(beta,no.exp(lp,'fp32',lib=FAST),'fp32')
            bq=no.mul(1-beta,no.exp(lq,'fp32',lib=FAST),'fp32')
            dl=no.mul(bq,no.sub(lq,lm,'fp32'),'fp32')
            li=no.add(no.mul(bp,no.sub(lp,lm,'fp32'),'fp32'),dl,'fp32')
        scale=no.div(no.const(1.),float(bt),'fp32',lib=FAST)
        li,dl=no.mul(li,scale,'fp32'),no.mul(dl,scale,'fp32')
        loss=no.add(loss,no.sum(no.reshape(li,(li.numel(),)),0,acc='fp32',out='fp32'),'fp32')
        sm=no.softmax(z,-1,acc='fp32',out='fp32')
        gl=no.cast(no.div(no.sub(dl,no.mul(sm,no.sum(dl,-1,True,acc='fp32',out='fp32'),'fp32'),'fp32'),temp,'fp32',lib=ACC),dt)
        dxs.append(_gemm(spec,gl,w,acc='fp32',out=dt))
        # addmm_: accumulate the existing lowp buffer in FP32, then one lowp store.
        dw=no.cast(no.add(dw,_gemm(spec,no.transpose(gl,0,1),xc,acc='fp32',out='fp32'),'fp32'),dt)
    return dict(loss=no.reshape(loss,(1,)),dX=no.cat(dxs,0),dW=dw)


def shadows(spec,inp,mode='accuracy'):
    c=spec['case']
    if c=='liger1329':return old.ref_cross_entropy(inp)
    if c=='liger1498':return old.ref_layer_norm(inp)
    if c=='liger986':return shadow_geglu(inp,mode)
    if c in ('liger92','unsloth10617'):return shadow_rms(spec,inp,mode)
    if c=='unsloth10616':return shadow_unsloth_ce(spec,inp)
    if c=='liger1433':return shadow_jsd(spec,inp)
    raise ValueError(c)
