"""Cross entropy via logsumexp."""
import torch

from .. import shadow as no


def cross_entropy(x, target, acc="fp32", out="fp32", reduction="none"):
    """loss_b = lse_b - x[b, target_b], lse = m + log(sum exp(x - m)) with the exact max shift; reduction 'mean'
    averages over the batch in acc."""
    xs = x if isinstance(x, no.Shadow) else no.shadow(x)
    m = no.shift_max(xs, -1)                          # exact shift for exact logits; max rule otherwise
    e = no.exp(no.sub(xs, m, out=acc), out=acc)
    s = no.sum(e, -1, keepdim=True, acc=acc, out=acc)
    lse = no.add(m, no.log(s, out=acc), out=acc)
    xt = no.gather(xs, -1, target.view(-1, 1))
    loss = no.sub(lse, xt, out=acc)
    loss = no.reshape(loss, loss.shape[:-1])
    if reduction == "mean":
        return no.mean(loss, 0, acc=acc, out=out)
    return no.cast(loss, out) if out != acc else loss

