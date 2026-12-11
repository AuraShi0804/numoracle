"""Independent Torch fp32/low-dtype emulation of the pinned Unsloth eager dataflow."""
import torch

from experiments.liger_subjects import EPS_RMS, f32


def emulate(op, inp):
    if op == 'rms_layernorm':
        x, w, dy = (inp[k].float() for k in ('X', 'W', 'dY'))
        dt, n = inp['X'].dtype, x.shape[-1]
        r = torch.rsqrt((x*x).sum(-1, keepdim=True)/n + f32(EPS_RMS))
        normed = x*r
        y = normed.to(dt)*inp['W']
        m = dy*w
        dx = r/n * (n*m - normed*(m*normed).sum(-1, keepdim=True))
        return dict(Y=y, dX=dx.to(dt))
    if op in ('swiglu', 'geglu'):
        x, up, g = (inp[k] for k in ('a', 'b', 'dc'))
        dt, xf = x.dtype, x.float()
        if op == 'swiglu':
            sig = torch.sigmoid(xf)
            f = (xf*sig).to(dt)
            c = f*up
            da = ((g*up).float()*sig*(1. + xf*(1. - sig))).to(dt)
            return dict(c=c, c_recomputed=c.clone(), da=da, db=g*f)
        s, k = f32(0.7978845608028654), f32(0.044715)
        c = (0.5*xf*(torch.tanh(s*xf*(1. + k*xf*xf)) + 1.)).to(dt)*up
        a = s*xf
        b = a*k*xf*xf
        t = 1. + torch.tanh(a+b)
        t2 = 0.5*t
        q2 = -t2*(t-2.)*(a+3.*b)
        fb = (t2*xf).to(dt)
        return dict(c=c, c_recomputed=fb*up, da=((g*up).float()*(t2+q2)).to(dt), db=g*fb)
    if op == 'cross_entropy':
        x, target = inp['X'].float(), inp['target']
        m = x.amax(-1, keepdim=True)
        lse = m + torch.exp(x-m).sum(-1, keepdim=True).log()
        loss = (lse - x.gather(1, target[:, None])).squeeze(-1)
        g = torch.exp(x-lse)
        g[torch.arange(x.shape[0]), target] -= 1.
        if inp.get('reduction', 'mean') == 'mean':
            loss = (loss.sum()/x.shape[0]).reshape(1)
            g = g * torch.tensor(1./x.shape[0], dtype=torch.float32)
        return dict(loss=loss, grad=g.to(inp['X'].dtype))
    if op == 'rope':
        cos, sin = inp['cos'][:, None], inp['sin'][:, None]
        ans = {}
        for name in ('q', 'k', 'dq', 'dk'):
            x1, x2 = inp[name].chunk(2, -1)
            c, s = cos[..., :x1.shape[-1]], sin[..., :x1.shape[-1]]
            if name.startswith('d'):
                ans[name] = torch.cat((x1*c+x2*s, x2*c-x1*s), -1)
            else:
                ans[name] = torch.cat((x1*c-x2*s, x2*c+x1*s), -1)
        return ans
    raise ValueError(op)
