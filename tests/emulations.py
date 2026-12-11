"""Data generators and EMULATED low-precision kernels (real torch dtype roundings) for the acceptance suite.

Every reference op gets (a) a 'correct' emulation in the kernel's natural order, (b) a 'correct' emulation with a
DIFFERENT reduction order (chunked sums), and (c) seeded bugs from oracle.py (kind='bug'; required=True for the five
classes the spec lists)."""
import math

import torch
import torch.nn.functional as F

from numoracle import formats as fm

BF16, F32, F64 = torch.bfloat16, torch.float32, torch.float64
KINDS = ("gauss", "t3", "outlier", "cancel")


def gen(kind, shape, seed, std=1.0):
    """Data in {gaussian, student-t(3), 1% outlier channels x20, near-cancellation (pairs x, -x + tiny)}."""
    g = torch.Generator().manual_seed(seed)
    if kind == "gauss":
        x = torch.randn(*shape, generator=g)
    elif kind == "t3":
        x = torch.distributions.StudentT(torch.tensor(3.0)).sample(shape) if False else \
            torch.randn(*shape, generator=g) / torch.sqrt(torch.distributions.Chi2(3.0).sample(shape) / 3) / math.sqrt(3.0)
    elif kind == "outlier":
        x = torch.randn(*shape, generator=g)
        ch = torch.rand(shape[-1], generator=g) < 0.01
        x[..., ch] *= 20.0
    elif kind == "cancel":
        x = torch.randn(*shape, generator=g)
        h = x[..., 0::2]
        x[..., 1::2] = -h[..., : x[..., 1::2].shape[-1]] + 1e-3 * torch.randn(*x[..., 1::2].shape, generator=g)
    else:
        raise ValueError(kind)
    return x * std


def rz_bf16(x32):
    """Truncating (round-toward-zero) cast fp32 -> bf16."""
    return (x32.contiguous().view(torch.int32) & -65536).view(torch.float32).to(BF16)


def rn(x, dt):
    return x.to(dt).to(x.dtype)


def chunked_sum(x, dim, c):
    """fp32 sum over dim in chunks of c, partials added sequentially (a different reduction order)."""
    parts = x.split(c, dim=dim)
    acc = torch.zeros_like(parts[0].sum(dim, keepdim=True))
    for p in parts:
        acc = acc + p.sum(dim, keepdim=True)
    return acc


def chunked_mm(A, B, c=64):
    """fp32 matmul with K split in chunks of c, partials added sequentially in fp32."""
    K = A.shape[-1]
    acc = None
    for s in range(0, K, c):
        p = A[..., s:s + c] @ B[..., s:s + c, :]
        acc = p if acc is None else acc + p
    return acc


# ---------------------------------------------------------------------------- quantizer emulations (oracle.py)
def q8(x):
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).to(x.dtype)


def fp8_quant(x, gran="tensor"):
    """Dynamic FP8: s = amax/448 (fp32), codes = e4m3(x / s). Returns (codes fp32, scale)."""
    amax = x.abs().amax() if gran == "tensor" else x.abs().amax(-1, keepdim=True)
    s = (amax / 448.0).float()
    return q8(x / s), s


def q_e2m1(r, mode="rn"):
    if mode == "rn":
        return fm.rn(r.to(F64), fm.E2M1).to(r.dtype)
    return fm.rz(r.to(F64).clamp(-6, 6), fm.E2M1).to(r.dtype)


def nvfp4(x, block=16, mode="rn"):
    R, K = x.shape
    xb = x.view(R, K // block, block)
    g = (x.abs().amax() / (448.0 * 6.0)).clamp_min(1e-30)
    amax_b = xb.abs().amax(-1, keepdim=True)
    sb = q8(amax_b / (6.0 * g))
    sb = torch.where(sb == 0, torch.ones_like(sb), sb)
    S = sb * g
    return (q_e2m1(xb / S, mode) * S).view(R, K)


def mxfp4(x, block=32, mode="rn"):
    R, K = x.shape
    xb = x.view(R, K // block, block)
    amax_b = xb.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    S = torch.exp2(torch.floor(torch.log2(amax_b)) - 2)
    return (q_e2m1(xb / S, mode) * S).view(R, K)


# ---------------------------------------------------------------------------- attention / norms (oracle.py)
def attn_emul(q, k, v, scale, P="bf16", denom="fp32", mask_shift=0, chunk=None):
    s = (q.float() @ k.float().transpose(-1, -2)) * scale
    L = s.shape[-1]
    i = torch.arange(L)
    s = s.masked_fill(i[None, :] > i[:, None] + mask_shift, float("-inf"))
    m = s.amax(-1, keepdim=True)
    p = torch.exp(s - m)
    if denom == "fp32":
        l = p.sum(-1, keepdim=True) if chunk is None else chunked_sum(p, -1, chunk)
    else:
        l = torch.zeros_like(m).to(BF16)
        for c in p.split(64, dim=-1):
            l = (l.float() + c.sum(-1, keepdim=True).to(BF16).float()).to(BF16)
        l = l.float()
    Pq = p.to(BF16).float() if P == "bf16" else q8(p * 448.0) / 448.0
    pv = Pq @ v.float() if chunk is None else chunked_mm(Pq, v.float(), chunk)
    return (pv / l).to(BF16)


def rmsq(x, w, eps=1e-6, order="ref", acc="fp32", scale="token", eps_after=False):
    xf = x.float()
    R, K = xf.shape
    if order == "ref":
        var = xf.pow(2).mean(-1, keepdim=True)
    elif acc == "fp32":
        var = (xf * xf).view(R, -1, 128).sum(-1).sum(-1, keepdim=True) / K
    else:
        parts = (xf * xf).view(R, -1, 128).sum(-1)
        vv = torch.zeros(R, 1, dtype=BF16)
        for j in range(parts.shape[1]):
            vv = (vv.float() + parts[:, j:j + 1].to(BF16).float()).to(BF16)
        var = vv.float() / K
    inv = (torch.rsqrt(var) + eps) if eps_after else torch.rsqrt(var + eps)
    y = xf * inv * w.float()
    yb = y.to(BF16).float()
    amax = yb.abs().amax(-1, keepdim=True) if scale == "token" else yb.abs().amax().expand(R, 1)
    s = amax.clamp_min(1e-12) / 448.0
    q = (yb / s).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return q, s, y


C0, C1 = math.sqrt(2 / math.pi), 0.044715


def gelu_liger(a):
    a3 = a * a * a
    t = torch.tanh(C0 * (a + C1 * a3))
    return 0.5 * a * (1 + t), t


def geglu_bwd_liger(a, b, g):
    gelu, t = gelu_liger(a)
    db = g * gelu
    term1 = 0.5 * (1 + t)
    term2 = 0.5 * a * (1 - t * t) * (C0 * (1 + 3 * C1 * a * a))
    da = g * b * (term1 + term2)
    return da, db


def swiglu_bwd_liger(a, b, g):
    s = torch.sigmoid(a)
    silu = a * s
    db = g * silu
    da = g * b * s * (1 + a * (1 - s))
    return da, db
