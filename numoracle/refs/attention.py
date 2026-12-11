"""Softmax and causal attention (FlashAttention numerics, see attn_emul in oracle.py)."""
import torch

from .. import shadow as no


def softmax(x, dim=-1, acc="fp32", out="bf16", mask=None):
    """p = softmax(x) composed from the rules in acc (exact max shift), stored in acc, then cast to out."""
    return no.cast(no.softmax(x, dim, acc=acc, out=acc, mask=mask), out)


def causal_mask(L, device=None):
    i = torch.arange(L, device=device)
    return i[None, :] > i[:, None]


def attention(q, k, v, scale, causal=True, acc="fp32", p_fmt="bf16", out="bf16"):
    """O = softmax(q k^T * scale) v with flash numerics: s = (q @ k^T) * scale in fp32; e = exp(s - m) rounded to p_fmt
    before the PV matmul; l = sum(e) in fp32; O = (e @ v) / l in fp32; cast to out."""
    s = no.mul(no.matmul(q, no.transpose(k, -1, -2), acc=acc, out=acc), scale, out=acc)
    mask = causal_mask(s.shape[-1]) if causal else None
    e, l = no.softmax_flash(s, -1, acc=acc, p_fmt=p_fmt, mask=mask)
    return no.cast(no.div(no.matmul(e, v, acc=acc, out=acc), l, out=acc), out)
