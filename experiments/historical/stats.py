"""Correct-run-only tolerance calibration and paired reporting. No oracle mathematics."""
import math
import numpy as np

# Both axes are a predeclared finite grid, not an optimization over all real tolerances.
GRID = np.r_[0.0, np.logspace(-10, 1, 177)]


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def mcnemar(a, b):
    """Exact two-sided paired binomial test on discordant Boolean outcomes."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n, k = n10 + n01, min(n10, n01)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)
    return dict(n10=n10, n01=n01, p_exact=p)


def signature_numpy(outputs, refs, grid=GRID):
    """F(r)=max(|o-ref|-r|ref|), C=max(|o-ref|/(1+|ref|))."""
    frontier = np.full(len(grid), -np.inf)
    tied = 0.0
    for key, o in outputs.items():
        o, r = np.asarray(o, np.float64).ravel(), np.asarray(refs[key], np.float64).ravel()
        if not np.all(np.isfinite(o)) or not np.all(np.isfinite(r)):
            return dict(frontier=[math.inf] * len(grid), tied=math.inf)
        e, mag = np.abs(o-r), np.abs(r)
        frontier = np.maximum(frontier, [np.max(e - rt * mag) for rt in grid])
        tied = max(tied, float(np.max(e / (1 + mag))))
    return dict(frontier=frontier.tolist(), tied=tied)


def signature(outputs, refs, grid=GRID):
    """GPU implementation, no (#elements × whole grid) temporary allocation."""
    import torch
    f, t = torch.full((len(grid),), -float('inf'), device=next(iter(outputs.values())).device,
                      dtype=torch.float64), 0.0
    witnesses, tied_witness = [None]*len(grid), None
    for k, o in outputs.items():
        shape = list(o.shape)
        r = refs[k].double().reshape(-1)
        o = o.double().reshape(-1)
        if not bool(torch.isfinite(o).all() & torch.isfinite(r).all()):
            return dict(frontier=[math.inf]*len(grid), tied=math.inf)
        e, mag = (o-r).abs(), r.abs()
        scaled = e/(1+mag); j = int(scaled.argmax()); value = float(scaled[j])
        if value > t:
            t = value
            tied_witness = dict(output=k,flat_index=j,shape=shape,o=float(o[j]),reference=float(r[j]))
        # 8 grid values at a time limits temporary GPU memory.
        for start in range(0, len(grid), 8):
            rt = torch.as_tensor(grid[start:start+8], dtype=torch.float64, device=o.device)
            values, indices = (e[None]-rt[:,None]*mag[None]).max(1)
            changed = (values > f[start:start+8]).cpu().tolist()
            data = torch.stack((indices.double(), o[indices], r[indices]),1).cpu().tolist()
            for offset, (changed_here, (index, observed, reference)) in enumerate(zip(changed,data)):
                if changed_here:
                    witnesses[start+offset] = dict(output=k,flat_index=int(index),shape=shape,o=observed,reference=reference)
            f[start:start+8] = torch.maximum(f[start:start+8], values)
    return dict(frontier=f.cpu().tolist(), tied=t, frontier_witness=witnesses, tied_witness=tied_witness)


def fit_grid(correct, grid=GRID):
    """Pareto frontier of zero-observed-FA GRID pairs, using correct runs only.

    A single pair is chosen with an a-priori tie-break: smallest atol+rtol,
    then smallest atol. Also return the full frontier for the hindsight envelope.
    No faulty-version output is supplied to this function.
    """
    if not correct:
        return None
    needed = np.maximum(0.0, np.max([s['frontier'] for s in correct], axis=0))
    ai = np.searchsorted(grid, needed, side='left')
    candidates = [(float(grid[a]), float(r), i) for i, (r,a) in enumerate(zip(grid,ai)) if a<len(grid)]
    if not candidates:
        return dict(status='grid_exhausted')
    # Remove dominated candidates. Increasing r can only justify strictly smaller a.
    pareto, best_a = [], float('inf')
    for a,r,i in candidates:
        if a < best_a:
            pareto.append(dict(atol=a, rtol=r, index=i))
            best_a = a
    choice = min(pareto, key=lambda p:(p['atol']+p['rtol'], p['atol'], p['rtol']))
    return dict(status='ok', **choice, pareto=pareto,
                selection='correct-only minimum atol+rtol on finite grid')


def fit_tied(correct):
    if not correct:
        return None
    t = max(s['tied'] for s in correct)
    if not math.isfinite(t):
        return dict(status='nonfinite_correct_output')
    # Next representable float avoids serialisation-boundary false alarms.
    t = float(np.nextafter(t, np.inf)) if t > 0 else 0.0
    return dict(status='ok', atol=t, rtol=t,
                selection='minimum tied tolerance on specified correct calibration set')


def fails(sig, params):
    if not params or params['status'] != 'ok':
        return None
    if 'index' in params:
        return bool(sig['frontier'][params['index']] > params['atol'])
    return bool(sig['tied'] > params['atol'])


def envelope_fails(sig, params):
    """Optimistic OR across zero-FA grid pairs. This is NOT one fixed tolerance."""
    if not params or params['status'] != 'ok':
        return None
    return any(sig['frontier'][p['index']] > p['atol'] for p in params['pareto'])
