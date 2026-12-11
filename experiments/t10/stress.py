"""Untuned S1–S4 activation shifts, with only finite-output domain restrictions.

Shift data operands; keep weights, upstream gradients, RoPE angles and SSD A/dt/
B/C/initial states at their existing seeded distributions. This isolates an
activation-distribution shift. Each unchanged field and each rescale is logged.
"""
import math
import torch

FAMILIES = ('S1', 'S2', 'S3', 'S4')
DATA_FIELDS = {'swiglu': ('a', 'b'), 'geglu': ('a', 'b'), 'rope': ('q', 'k')}


def sample(family, shape, seed, dtype):
    g = torch.Generator().manual_seed(seed)
    if family == 'S1':
        z = torch.randn(shape, generator=g, dtype=torch.float64)
        chi = torch.randn((3, *shape), generator=g, dtype=torch.float64).square().sum(0)
        x = z / (chi / 3).sqrt()
        x /= x.abs().median().clamp_min(torch.finfo(torch.float64).tiny)
    elif family == 'S2':
        ex = -3 + 6 * torch.rand(shape, generator=g, dtype=torch.float64)
        sign = 2 * torch.randint(0, 2, shape, generator=g) - 1
        x = sign * 10.0**ex
    elif family == 'S3':
        x = 1000 + torch.randn(shape, generator=g, dtype=torch.float64)
    elif family == 'S4':
        x = torch.randn(shape, generator=g, dtype=torch.float64) * 2.0**(-20 if dtype == torch.float16 else -100)
    else:
        raise ValueError(family)
    return x


def finite_exact(refs):
    """Check representability in the actual output format, not finiteness of B."""
    for s in refs.values():
        maximum = s.fmt.max if s.fmt is not None else torch.finfo(torch.float32).max
        if not bool((torch.isfinite(s.v) & (s.v.abs() <= maximum)).all()):
            return False
    return True


def shifted_inputs(subject, op, shape, dtype, seed, family, device, config='default'):
    if op == 'cross_entropy' and config == 'default':
        config = 'mean'
    inp = subject.make_inputs(op, shape, dtype, seed, 'gauss', device)
    if hasattr(subject, 'configure_inputs'):
        subject.configure_inputs(op, inp, config)
    fields = DATA_FIELDS.get(op, ('X',))
    notes = dict(family=family, shifted=list(fields),
                 retained=[k for k in inp if k not in fields], adjustments=[])
    for j, key in enumerate(fields):
        old = inp[key]
        x = sample(family, old.shape, seed * 7919 + 101 * j + 73, old.dtype)
        limit = torch.finfo(old.dtype).max
        if bool((x.abs() > limit).any()):
            notes['adjustments'].append(dict(field=key, action='clip_to_input_dtype', limit=limit))
            x = x.clamp(-limit, limit)
        inp[key] = x.to(device=device, dtype=old.dtype)
    # Only exact outputs determine admission: an infinite error bound is retained.
    refs = subject.numoracle_ref(op, inp)
    if finite_exact(refs):
        return inp, refs, notes
    # Find the largest common scale on data operands whose exact outputs fit.
    # b alone is linear for gated activations and preserves the shifted gate a.
    scale_fields = ('b',) if op in ('swiglu', 'geglu') else fields
    originals = {key: inp[key].clone() for key in scale_fields}
    def attempt(scale):
        for key in scale_fields:
            inp[key] = (originals[key].double() * scale).to(originals[key].dtype)
        return subject.numoracle_ref(op, inp)
    lo, hi = 0., 1.
    zero = attempt(0.)
    if not finite_exact(zero):
        raise ValueError(f'{subject.name}/{op}: finite-output restriction cannot be achieved by scaling data operands')
    best = zero
    for _ in range(32):
        mid = (lo + hi) / 2
        trial = attempt(mid)
        if finite_exact(trial):
            lo, best = mid, trial
        else:
            hi = mid
    refs = attempt(lo)
    assert finite_exact(refs)
    notes['adjustments'].append(dict(fields=list(scale_fields), action='largest_finite_exact_scale',
                                     scale=lo, infeasible_scale=hi, search_iterations=32))
    return inp, refs, notes
