"""Replay CPU ATen arithmetic with mpmath (100 digits), failing on unsupported ops.

Inputs and Python binary64 constants are interpreted exactly. This validates evaluation
of the implemented rules, not their mathematical assumptions or GPU library profiles.
No high-precision result is copied from a float64 arithmetic output.
"""
import math
import numbers
import numpy as np
import mpmath as mp
import torch
from torch.utils._python_dispatch import TorchDispatchMode


def scalar(x):
    if isinstance(x,(bool,np.bool_)): return bool(x)
    if isinstance(x,(int,np.integer)): return int(x)
    if isinstance(x,mp.mpf): return x
    return mp.mpf(float(x))


def array(x):
    a=np.asarray(x)
    return np.array([scalar(v) for v in a.flat],dtype=object).reshape(a.shape)


def apply(f,*a):
    return np.vectorize(f,otypes=[object])(*a)


class MPReplay(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.values={}
        self.keep=[]
        self.ops=set()

    def get(self,t):
        if not isinstance(t,torch.Tensor):
            if isinstance(t,tuple): return tuple(self.get(x) for x in t)
            if isinstance(t,list): return [self.get(x) for x in t]
            if isinstance(t,(float,int,bool)): return scalar(t)
            return t
        key=id(t)
        if key not in self.values:
            source=t.detach().cpu()
            # Widening an input bf16 value is exact; NumPy has no bf16 dtype.
            if source.dtype==torch.bfloat16:source=source.to(torch.float64)
            self.values[key]=array(source.numpy())
            self.keep.append(t)
        return self.values[key]

    def remember(self,t,value):
        if isinstance(t,torch.Tensor):
            a=np.asarray(value,dtype=object)
            assert a.shape==tuple(t.shape),(t.shape,a.shape)
            self.values[id(t)]=a.copy();self.keep.append(t)
        elif isinstance(t,(tuple,list)):
            for x,y in zip(t,value):self.remember(x,y)

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        out=func(*args,**kwargs)
        name=str(func).split('.')[1]
        self.ops.add(str(func))
        a=[self.get(x) for x in args]
        k=kwargs
        binary={'rsub':lambda x,y:y-x,'add':lambda x,y:x+y,'sub':lambda x,y:x-y,'mul':lambda x,y:x*y,
                'div':lambda x,y:x/y,'pow':lambda x,y:x**y,
                'maximum':lambda x,y:max(x,y),'minimum':lambda x,y:min(x,y),
                'eq':lambda x,y:x==y,'ne':lambda x,y:x!=y,'lt':lambda x,y:x<y,
                'le':lambda x,y:x<=y,'gt':lambda x,y:x>y,'ge':lambda x,y:x>=y,
                'bitwise_and':lambda x,y:bool(x) and bool(y),'bitwise_or':lambda x,y:bool(x) or bool(y)}
        unary={'abs':abs,'neg':lambda x:-x,'sqrt':mp.sqrt,'rsqrt':lambda x:1/mp.sqrt(x),
               'exp':mp.exp,'exp2':lambda x:mp.power(2,x),'log':mp.log,'tanh':mp.tanh,
               'sigmoid':lambda x:1/(1+mp.exp(-x)),'erf':mp.erf,'sin':mp.sin,'cos':mp.cos,
               'reciprocal':lambda x:1/x,'sign':mp.sign,'floor':mp.floor,'ceil':mp.ceil,'round':lambda x:int(mp.nint(x)),
               'isnan':mp.isnan,'isinf':mp.isinf,'isfinite':mp.isfinite,
               'bitwise_not':lambda x:not bool(x)}
        if name in binary:
            y=a[1]
            if name in ('add','sub'):y=np.asarray(y)*scalar(k.get('alpha',1))
            r=apply(binary[name],a[0],y)
        elif name in unary:r=apply(unary[name],a[0])
        elif name in ('detach','alias','clone','lift_fresh'):r=a[0]
        elif name in ('_to_copy','to'):
            r=a[0]
            if not out.dtype.is_floating_point:r=apply(lambda x:int(x),r)
        elif name in ('view','reshape','_unsafe_view'):r=np.asarray(a[0]).reshape(tuple(int(x) for x in a[1]))
        elif name=='expand':
            shape=tuple(int(v) if v!=-1 else a[0].shape[i-len(a[1])+a[0].ndim] for i,v in enumerate(a[1]))
            r=np.broadcast_to(a[0],shape)
        elif name=='permute':r=np.transpose(a[0],tuple(int(x) for x in a[1]))
        elif name=='transpose':r=np.swapaxes(a[0],int(a[1]),int(a[2]))
        elif name=='t':r=np.transpose(a[0])
        elif name=='unsqueeze':r=np.expand_dims(a[0],int(a[1]))
        elif name=='squeeze':r=np.squeeze(a[0],axis=None if len(a)<2 else int(a[1]))
        elif name in ('sum','mean','amax','amin','any','all'):
            axes=a[1] if len(a)>1 else None
            if isinstance(axes,(list,tuple)):axes=tuple(int(x) for x in axes) or None
            elif axes is not None:axes=int(axes)
            keep=bool(a[2]) if len(a)>2 else bool(k.get('keepdim',False))
            fun={'sum':np.sum,'mean':np.mean,'amax':np.max,'amin':np.min,'any':np.any,'all':np.all}[name]
            r=fun(a[0],axis=axes,keepdims=keep)
        elif name=='cumsum':r=np.cumsum(a[0],axis=int(a[1]))
        elif name in ('mm','bmm','matmul'):r=np.matmul(a[0],a[1])
        elif name=='where':r=np.where(np.asarray(a[0],dtype=bool),a[1],a[2])
        elif name in ('clamp','clamp_min','clamp_max'):
            lo=k.get('min',a[1] if len(a)>1 else None);hi=k.get('max',a[2] if len(a)>2 else None)
            if name=='clamp_max':hi=lo;lo=None
            r=apply(lambda x:max(x,scalar(lo)) if lo is not None else x,a[0])
            if hi is not None:r=apply(lambda x:min(x,scalar(hi)),r)
        elif name=='nan_to_num':
            nan=scalar(k.get('nan',a[1] if len(a)>1 else 0.))
            pos=scalar(k.get('posinf',a[2] if len(a)>2 and a[2] is not None else float.fromhex('0x1.fffffffffffffp+1023')))
            neg=scalar(k.get('neginf',a[3] if len(a)>3 and a[3] is not None else -float.fromhex('0x1.fffffffffffffp+1023')))
            r=apply(lambda x:nan if mp.isnan(x) else pos if x==mp.inf else neg if x==-mp.inf else x,a[0])
        elif name in ('zeros_like','ones_like','full_like'):
            v=0 if name=='zeros_like' else 1 if name=='ones_like' else a[1]
            r=np.full(a[0].shape,scalar(v),dtype=object)
        elif name=='scalar_tensor':r=np.asarray(scalar(a[0]),dtype=object)
        elif name in ('zeros','ones','full'):
            v=0 if name=='zeros' else 1 if name=='ones' else a[1]
            r=np.full(tuple(a[0]),scalar(v),dtype=object)
        elif name=='arange':
            if len(a)==1: start,stop,step=0,a[0],1
            else:start,stop,step=a[0],a[1],a[2] if len(a)>2 else 1
            r=array(np.arange(int(start),int(stop),int(step)))
        elif name=='frexp':
            r=(apply(lambda x:mp.frexp(x)[0],a[0]),apply(lambda x:mp.frexp(x)[1],a[0]))
        elif name=='slice':
            idx=[slice(None)]*a[0].ndim
            idx[int(a[1])]=slice(int(a[2]),int(a[3]),int(a[4]) if len(a)>4 else 1)
            r=a[0][tuple(idx)]
        elif name=='select':r=np.take(a[0],int(a[2]),axis=int(a[1]))
        elif name=='cat':r=np.concatenate(a[0],axis=int(a[1]) if len(a)>1 else 0)
        elif name=='stack':r=np.stack(a[0],axis=int(a[1]) if len(a)>1 else 0)
        elif name=='index_put_':
            r=np.array(a[0],dtype=object,copy=True)
            idx=tuple(slice(None) if i is None else np.asarray(i,dtype=int) for i in a[1])
            if len(a)>3 and a[3]:r[idx]+=a[2]
            else:r[idx]=a[2]
            self.remember(args[0],r)
        elif name=='gather':r=np.take_along_axis(a[0],np.asarray(a[2],dtype=int),axis=int(a[1]))
        elif name=='sort':
            axis=int(a[1]) if len(a)>1 else -1
            idx=np.argsort(a[0],axis=axis)
            if len(a)>2 and a[2]:idx=np.flip(idx,axis=axis)
            r=(np.take_along_axis(a[0],idx,axis=axis),array(idx))
        elif name=='masked_fill':r=np.where(np.asarray(a[1],dtype=bool),a[2],a[0])
        elif name=='softplus':
            beta=a[1] if len(a)>1 else 1;threshold=a[2] if len(a)>2 else 20
            r=apply(lambda x:x if beta*x>threshold else mp.log(1+mp.exp(beta*x))/beta,a[0])
        elif name=='_local_scalar_dense':
            value=np.asarray(a[0]).item()
            if isinstance(out,bool) and bool(value)!=out:raise AssertionError('high-precision control-flow disagreement')
            return out
        else:raise NotImplementedError(f'mpmath replay needs {func}')
        self.remember(out,r)
        return out
