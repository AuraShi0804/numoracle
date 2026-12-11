"""Pass/fail checks, in two layers (Addendum 2, section 2; Addendum 3, section 3).

Certified layer (DEFAULT verdict, assumption A1 only, sound under any dependence between elements):
  check_max      |o - v| <= B = D + min(Wt, lam R) for every element
  check_rounded  RN_out(v_pre - B_pre) <= o <= RN_out(v_pre + B_pre) for every element (interval rule)
  lam = sqrt(2 ln(8 N / delta)): one pre-store tail event per output element, of probability exp(1/2) delta / (4 N),
  covers both certified checks (terminal-store lemma), exp(1/2) delta/4 in total; delta/2 for the event G of the
  propagation, asserted via M_int * 2 exp(-lam_i^2/2) <= delta/2. With fixed_inputs=True: B = D + Wt (no A1).
Statistical layer (reported separately: pass / fail / inconclusive), assumptions A1, A2 or the worst model,
A3 (independence between units), A4 (Var(z^2) <= 2):
  check_moment   unit-averaged standardized squared error vs a Bernstein-type threshold
  check_flips    number of non-exact units vs a Bernstein budget
Every check returns {layer, check, verdict, assumptions_used, details}.
"""
import math

import torch

from . import formats as fm
from .shadow import CFG, DELTA, F64, flip_prob, lam_N, p_not_G

LOWP = {"bf16", "fp16", "e4m3", "e5m2", "e2m1"}
# Certified layer: the paper's assumptions (Section 3.3). A1 rounding model (centered errors bounded by half the local
# spacing; semantic casts, quantizer scales and terminal stores are deterministic RN), A2 library profiles and
# accumulator model, A3 finite domain (otherwise inconclusive), A4 float64 evaluation allowance.
A_CERT = ["A1 rounding model", "A2 library and accumulator model", "A3 finite domain", "A4 float64 allowance"]
A_FIXED = ["A2 library and accumulator model", "A3 finite domain", "A4 float64 allowance"]
# Statistical (diagnostic) layer only; not part of the certified guarantee.
A3 = "S1: independence between units"
A4 = "S2: standardized errors with Var(z^2) <= 2"


def _rep(layer, check, verdict, assumptions, **details):
    return dict(layer=layer, check=check, verdict=verdict, assumptions_used=list(assumptions), details=details)


def _uncertified(S, mask):
    """Elements outside A3: no finite bound. A semantic-cast overflow (S.no_finite_bound) is tensor-level."""
    return torch.ones_like(mask) if S.no_finite_bound else mask


def _verdict(bad, unc):
    return "fail" if bool(bad.any()) else ("inconclusive" if bool(unc.any()) else "pass")


def _combine_cert(verdicts):
    v = list(verdicts)
    return "fail" if "fail" in v else ("inconclusive" if "inconclusive" in v else "pass")


def _o(o, S):
    return torch.as_tensor(o).to(F64).expand(S.shape)


def _first(mask, k=20, **cols):
    idx = mask.flatten().nonzero().flatten()[:k]
    shape = mask.shape
    out = []
    for i in idx.tolist():
        nd = []
        r = i
        for s in reversed(shape):
            nd.append(r % s); r //= s
        out.append(dict(index=tuple(reversed(nd)), **{n: float(t.flatten()[i]) for n, t in cols.items()}))
    return out


# ============================================================================ certified layer
def _assert_G(S, delta):
    """Addendum 4 section 1: M_int * 2 exp(-lam_i^2/2) <= delta/2."""
    assert p_not_G(S.m_int) <= delta / 2, f"M_int = {S.m_int} too large for lam_i = {CFG['lam_i']}"


def certified_bound(S, delta=DELTA, fixed_inputs=None, *, N=None):
    """A5.6 implementation allowance applied to the mathematical per-tensor/kernel bound."""
    B = S.bound(S.numel() if N is None else N, delta, fixed_inputs)
    return (1 + 2.0 ** -15) * B + 2.0 ** -40 * S.v.abs()


def check_max(o, S, delta=DELTA, fixed_inputs=None, *, _N=None):
    """Per-tensor guarantee: compare to B_impl; construction/check modes must agree.

    Elements without a finite bound (A3 not certified: an infinite bound, or a semantic cast whose input interval
    overflows) are uncertified: they are neither passed nor failed, and if no certified element fails the verdict is
    "inconclusive". _N is reserved for check_kernel's shared budget.
    """
    fixed_inputs = S.mode(fixed_inputs)
    o = _o(o, S)
    _assert_G(S, delta)
    N = S.numel() if _N is None else _N
    lam = lam_N(N, delta)
    B = certified_bound(S, delta, fixed_inputs, N=N)
    fin = torch.isfinite(S.v)
    err = (o - S.v).abs()
    ok = torch.where(fin, err <= B, ~torch.isfinite(o))
    # Outside A3 (audit F4): an element whose exact value is not finite (0/0, 1/0) or whose bound is not finite has
    # no certificate; it is neither passed nor failed. A finite reference with a nonfinite output still fails.
    unc = _uncertified(S, ~fin | ~torch.isfinite(B))
    ratio = torch.where(B > 0, err / B.clamp_min(1e-300), torch.where(err > 0, math.inf, 0.0))
    ratio = torch.where(fin & ~unc, torch.nan_to_num(ratio, nan=math.inf), torch.zeros_like(ratio))
    ratio = torch.where(ok | ~fin | unc, ratio, torch.maximum(ratio, torch.ones_like(ratio)))
    bad = ~ok & ~unc
    mr = float(ratio.max()) if ratio.numel() else 0.0
    return _rep("certified", "check_max", _verdict(bad, unc),
                A_FIXED if fixed_inputs else A_CERT,
                N=N, output_numel=S.numel(), C=S.ncomp, lam=lam, M_int=S.m_int,
                fixed_inputs=fixed_inputs, max_ratio=mr, n_fail=int(bad.sum()),
                no_finite_bound=S.no_finite_bound, n_unbounded=int(torch.isinf(S.D).sum()),
                n_uncertified=int(unc.sum()),
                worst=_first(ratio >= mr if mr > 0 else bad, 5, o=o, v=S.v, bound=B),
                failures=_first(bad, 20, o=o, v=S.v, bound=B))


def check_rounded(o, S, delta=DELTA, fmt=None, fixed_inputs=None, *, _N=None):
    """Per-tensor guarantee: RN(nextdown(v_pre-B_impl)) <= o <= RN(nextup(v_pre+B_impl)).

    Both the construction mode and the intermediate good-event budget are checked.
    """
    fixed_inputs = S.mode(fixed_inputs)
    _assert_G(S, delta)
    pre = S.pre
    if pre is None:
        raise ValueError("check_rounded requires a pre-rounding Shadow")
    pre.mode(fixed_inputs)
    f = fm.get(fmt or S.fmt)
    o = _o(o, S)
    N = pre.numel() if _N is None else _N
    lam = lam_N(N, delta)
    Bp = certified_bound(pre, delta, fixed_inputs, N=N)
    lower = torch.nextafter(pre.v - Bp, torch.full_like(pre.v, -math.inf))
    upper = torch.nextafter(pre.v + Bp, torch.full_like(pre.v, math.inf))
    lo, hi = fm.rn(lower, f), fm.rn(upper, f)
    r = fm.rn(pre.v, f)
    fin = torch.isfinite(pre.v)
    ok = torch.where(fin, (lo <= o) & (o <= hi), ~torch.isfinite(o))
    unc = _uncertified(S, ~fin | ~torch.isfinite(Bp))
    exact = o == r
    bad = ~ok & ~unc
    return _rep("certified", "check_rounded", _verdict(bad, unc),
                A_FIXED if fixed_inputs else A_CERT,
                fmt=f.name, N=N, output_numel=pre.numel(), C=pre.ncomp, lam=lam,
                M_int=S.m_int, no_finite_bound=S.no_finite_bound, n_exact=int(exact.sum()),
                n_allowed_flips=int((ok & ~exact & ~unc).sum()), n_disallowed=int(bad.sum()),
                n_uncertified=int(unc.sum()),
                disallowed=_first(bad, 20, o=o, v_pre=pre.v, rn_v_pre=r, lo=lo, hi=hi))


# ============================================================================ statistical layer
def _units(S):
    E = sorted(S.exact_axes())
    others = [d for d in range(S.ndim) if d not in E]
    G = math.prod(S.shape[d] for d in others)
    perm = others + E

    def view(t):
        return t.expand(S.shape).permute(perm).reshape(G, -1)
    return G, E, view


def _unravel(flat, shape):
    out = []
    for s in reversed(shape):
        out.append(flat % s)
        flat = flat // s
    return list(reversed(out))


def design_effect(S, model, vtot, n_pairs=1000, seed=0):
    """Design effect for contraction-shared axes (Addendum 2): sample pairs of elements that differ only along a
    contraction-shared axis, correlation from the known matmul structure (cov(C_ij, C_ij') = sum_k VA_ik B_kj B_kj',
    and symmetrically for VB) times the share of that component in each element's variance; rho_bar = mean (clipped
    at 0); deff = prod over axes of 1 + (m - 1) rho_bar."""
    g = torch.Generator().manual_seed(seed)
    total, per_axis = 1.0, {}
    for ax in sorted(S.ctr_axes()):
        m = S.shape[ax]
        if m < 2:
            continue
        info = S.deff[ax]
        V = info["Vu" if model == "uniform" else "Vw"]
        other = info["other"]
        s = torch.zeros(S.shape, dtype=F64, device=S.v.device)
        for c in S.comps.values():
            if ax in c.ctr:
                s = s + (c.Vu if model == "uniform" else c.Vw).sqrt()
        Vc = s * s
        flat = torch.randint(0, S.numel(), (n_pairs,), generator=g)
        alt = (_unravel(flat, S.shape)[ax] + torch.randint(1, m, (n_pairs,), generator=g)) % m
        flat, alt = flat.to(S.v.device), alt.to(S.v.device)
        idx = _unravel(flat, S.shape)
        idx2 = list(idx)
        idx2[ax] = alt
        b = tuple(idx[:-2])
        if info["side"] == "A":                    # pairs differ along N: (i, j) vs (i, j')
            i, j, j2 = idx[-2], idx[-1], alt
            Va = V[b + (i,)]                       # [n, K]
            oT = other.transpose(-1, -2)
            Bj, Bj2 = oT[b + (j,)], oT[b + (j2,)]
            cov = (Va * Bj * Bj2).sum(-1)
            va1, va2 = (Va * Bj * Bj).sum(-1), (Va * Bj2 * Bj2).sum(-1)
        else:                                      # pairs differ along M: (i, j) vs (i', j)
            i, i2, j = idx[-2], alt, idx[-1]
            Vb = V.transpose(-1, -2)[b + (j,)]    # [n, K]
            Ai, Ai2 = other[b + (i,)], other[b + (i2,)]
            cov = (Vb * Ai * Ai2).sum(-1)
            va1, va2 = (Vb * Ai * Ai).sum(-1), (Vb * Ai2 * Ai2).sum(-1)
        corr = torch.where((va1 > 0) & (va2 > 0), cov / (va1 * va2).clamp_min(1e-300).sqrt(), torch.zeros_like(cov))
        e1, e2 = tuple(idx), tuple(idx2)
        share = (Vc[e1] * Vc[e2] / (vtot[e1] * vtot[e2]).clamp_min(1e-300)).sqrt().clamp(max=1)
        rho_bar = max(0.0, float((corr * share).mean()))
        d = 1 + (m - 1) * rho_bar
        per_axis[ax] = dict(m=m, rho_bar=rho_bar, deff=d)
        total *= d
    return total, per_axis


def tie_fraction(S):
    ref = S.pre if S.pre is not None else S
    f = S.fmt or fm.FP32
    fin = torch.isfinite(ref.v)
    if not bool(fin.any()):
        return 0.0
    return float(fm.tie_mask(ref.v[fin], f).double().mean())


def check_moment(o, S, delta=DELTA, slack=1.25, model="auto", fixed_inputs=None):
    """Statistical moment test over units (Addendum 2): unit statistic = mean z_i^2, z_i^2 = (o_i - v_i)^2 /
    (slack (D_i + sqrt(V_tot,i))^2) (Addendum 4 section 3), V_tot from Vu ("uniform") or Vw ("worst"); Z = mean over units;
    tau = 1 + sqrt(4t/neff) + 10t/neff, t = ln(1/delta); neff < 64 -> inconclusive. model="auto" uses "worst" if the
    tie fraction > 1e-3 or fixed_inputs, else "uniform" (Addendum 1 D). fixed_inputs=True -> "inconclusive (fixed inputs)"
    (Addendum 4 section 6)."""
    o = _o(o, S)
    tf = tie_fraction(S)
    fixed_inputs = S.mode(fixed_inputs)
    chosen = model if model != "auto" else ("worst" if (tf > 1e-3 or fixed_inputs) else "uniform")
    vtot = (S.D + S.Vt(chosen).sqrt()) ** 2
    den = slack * vtot
    valid = torch.isfinite(S.v) & torch.isfinite(S.D) & (den > 0)
    z2 = torch.where(valid, (o - S.v) ** 2 / den.clamp_min(1e-300), torch.zeros_like(den))
    z2 = torch.where(valid & ~torch.isfinite(o), torch.full_like(z2, math.inf), z2)
    G, E, view = _units(S)
    cnt = view(valid.to(F64)).sum(1)
    um = view(z2).sum(1) / cnt.clamp_min(1)
    keep = cnt > 0
    Z = float(um[keep].mean()) if bool(keep.any()) else 0.0
    deff, per_axis = design_effect(S, chosen, vtot) if S.ctr_axes() else (1.0, {})
    n_valid = int(valid.sum())
    G_eff = int(keep.sum())
    neff = min(G_eff, n_valid / deff) if per_axis else G_eff
    t = math.log(1 / delta)
    tau = 1 + math.sqrt(4 * t / max(neff, 1e-9)) + 10 * t / max(neff, 1e-9)
    assume = ["A1", "S3: uniform model (generic positions)" if chosen == "uniform" else "worst-case second moment (A1 only)", A3, A4]
    if fixed_inputs:
        verdict = "inconclusive"
        assume = ["fixed inputs: A1 does not hold"]
    elif neff < 64:
        verdict = "inconclusive"
    elif Z <= tau:
        verdict = "pass"
    elif model == "uniform" and tf > 1e-3:
        verdict = "assumption_violation"           # A2 violated by the inputs, not a kernel bug
    else:
        verdict = "fail"
    return _rep("statistical", "check_moment", verdict, assume, model=chosen, tie_fraction=tf, Z=Z, tau=tau,
                neff=neff, G=G, exact_share_axes=E, deff=deff, deff_axes=per_axis, slack=slack)


def check_flips(o, S, delta=DELTA, fixed_inputs=None):
    """Statistical flip-count budget over units (Addendum 2): a unit is flipped if any element has o != RN_out(v_pre);
    q_unit = min(1, sum q_i), q_i from Addendum 1 C4 with D_pre, P_pre = R_pre^2; budget = Bernstein over units,
    mu + sqrt(2 mu ln(1/delta)) + ln(1/delta)/3. G < 64 -> inconclusive."""
    fixed_inputs = S.mode(fixed_inputs)
    pre, f = S.pre, S.fmt
    o = _o(o, S)
    r, _, _, dist = fm.boundary_info(pre.v, f)
    Rp = pre.R()
    q = flip_prob(dist, pre.D, Rp * Rp)
    fin = torch.isfinite(pre.v)
    nonexact = (o != r) & fin
    G, E, view = _units(S)
    flipped = view(nonexact.to(F64)).sum(1) > 0
    q_unit = view(torch.where(fin, q, torch.zeros_like(q))).sum(1).clamp(max=1.0)
    mu = float(q_unit.sum())
    t = math.log(1 / delta)
    budget = mu + math.sqrt(2 * mu * t) + t / 3
    n = int(flipped.sum())
    verdict = "inconclusive" if (G < 64 or fixed_inputs) else ("pass" if n <= budget else "fail")
    return _rep("statistical", "check_flips", verdict, ["A1", A3], G=G, exact_share_axes=E, flipped_units=n,
                expected=mu, budget=budget, nonexact_elements=int(nonexact.sum()))


# ============================================================================ combined
def _combine_stat(reps):
    vs = [r["verdict"] for r in reps]
    if "fail" in vs:
        return "fail"
    if "assumption_violation" in vs:
        return "assumption_violation"
    if all(v == "pass" for v in vs):
        return "pass"
    return "inconclusive"


def check(o, S, delta=DELTA, slack=1.25, model="auto", fixed_inputs=None, *, _N=None):
    """Both layers. Certified: check_max, plus check_rounded when the last step rounds to a low-precision format and
    S.pre exists. Statistical: check_moment, plus check_flips when check_rounded applies."""
    fixed_inputs = S.mode(fixed_inputs)
    rounded = S.pre is not None and S.fmt is not None and S.fmt.name in LOWP
    cert = [check_max(o, S, delta, fixed_inputs, _N=_N)]
    cert_rounded = S.pre is not None and S.fmt is not None and (rounded or _N is not None)
    if cert_rounded:
        cert.append(check_rounded(o, S, delta, fixed_inputs=fixed_inputs, _N=_N))
    stat = [check_moment(o, S, delta, slack, model, fixed_inputs)]
    if rounded:
        stat.append(check_flips(o, S, delta, fixed_inputs))
    cv = _combine_cert(r["verdict"] for r in cert)
    return dict(certified=_rep("certified", "check", cv, A_CERT, checks=cert),
                statistical=_rep("statistical", "check", _combine_stat(stat),
                                 sorted({a for r in stat for a in r["assumptions_used"]}), checks=stat),
                ratio=cert[0]["details"]["max_ratio"], Z=stat[0]["details"]["Z"])


def check_kernel(outputs, delta=DELTA, *, fixed_inputs=None, slack=1.25, model="auto"):
    """A5.5: one certified delta budget for a dict name -> (output, Shadow).

    N_tot counts output elements once. Summing each output's m_int is a conservative
    whole-call intermediate count (shared ancestors can be counted more than once).
    The optional statistical layer remains diagnostic; it is not part of this guarantee.
    """
    if not outputs:
        raise ValueError("check_kernel requires at least one output")
    N = sum(S.numel() for _, S in outputs.values())
    M = sum(S.m_int for _, S in outputs.values())
    for _, S in outputs.values():
        S.mode(fixed_inputs)
    if p_not_G(M) > delta / 2:
        raise AssertionError(f"whole-kernel M_int = {M} too large for lam_i = {CFG['lam_i']}")
    reports = {name: check(o, S, delta, slack, model, fixed_inputs, _N=N)
               for name, (o, S) in outputs.items()}
    verdict = _combine_cert(r["certified"]["verdict"] for r in reports.values())
    cert = _rep("certified", "check_kernel", verdict,
                sorted({a for r in reports.values() for a in r["certified"]["assumptions_used"]}),
                N_tot=N, M_int=M, lam=lam_N(N, delta), delta=delta)
    return dict(verdict=verdict, certified=cert, outputs=reports)


def format_report(rep, indent=""):
    """One-line-per-check text rendering of a check() result."""
    lines = []
    for layer in ("certified", "statistical"):
        L = rep[layer]
        lines.append(f"{indent}{layer}: {L['verdict']}")
        for c in L["details"]["checks"]:
            d = c["details"]
            keys = [k for k in ("max_ratio", "n_fail", "n_exact", "n_allowed_flips", "n_disallowed", "model", "tie_fraction",
                                "Z", "tau", "neff", "G", "flipped_units", "budget") if k in d]
            lines.append(f"{indent}  {c['check']:14s} {c['verdict']:13s} " + ", ".join(
                f"{k}={d[k]:.4g}" if isinstance(d[k], float) else f"{k}={d[k]}" for k in keys))
    return "\n".join(lines)


# ============================================================================ quantized outputs (E4)
def _group_view(t, granularity):
    shape = t.shape
    if granularity == "tensor":
        return t.reshape(1, -1)
    if granularity == "row":
        return t.reshape(-1, shape[-1])
    g = int(granularity.split(":")[1])
    return t.reshape(-1, g)


def check_quantized(codes_k, scales_k, codes_ref, scales_ref, S_pre, fmt="e4m3", granularity="row", delta=DELTA):
    """Flip-budget check for quantized OUTPUTS (port of flip_budget + E4 logic of oracle.py).
    S_pre is the parity-mode (semantic) shadow of the value z that gets scaled and quantized (e.g. bf16(y)); each
    element of z may flip by one ulp of its format with probability S_pre.flipq (Addendum 1 C4).
    Certified: every differing code differs by exactly one grid step, every kernel scale is one of the scales reachable
    by one-ulp flips of the group amax. Statistical (units = scale groups): a unit is flipped if its scale or any code
    differs; q_unit = min(1, P(scale flip) + sum of element flip probabilities with the scale unchanged); Bernstein
    budget over units; G < 64 -> inconclusive."""
    f, pf = fm.get(fmt), S_pre.fmt
    T = lambda t: torch.as_tensor(t).to(F64)
    ck, cr, sk = T(codes_k), T(codes_ref), T(scales_k).expand(T(codes_ref).shape[:-1] + (1,)) if granularity == "row" else T(scales_k)
    sr = T(scales_ref)
    z = S_pre.v
    q = S_pre.flipq if S_pre.flipq is not None else torch.ones_like(z)
    gv = lambda t: _group_view(t.expand(z.shape) if t.shape != z.shape else t, granularity)
    code_of = lambda zz, s: fm.rn(fm.rn(zz / s, fm.FP32).clamp(-f.max, f.max), f)
    zdn, zup = fm.neighbors(z, pf)
    s_full = sr.expand(z.shape) if sr.shape != z.shape else sr
    ce = (code_of(zdn, s_full) != cr) | (code_of(zup, s_full) != cr)
    q_elem = torch.where(ce, q, torch.zeros_like(q))
    az = z.abs()
    amax = gv(az).amax(-1, keepdim=True)
    cand = (gv(az) == amax) | (gv(torch.maximum(zdn.abs(), zup.abs())) > amax)
    p_scale = (gv(q) * cand).sum(-1).clamp(max=1.0)
    adn, aup = fm.neighbors(amax, pf)
    s_alt = [fm.rn(a.clamp_min(1e-12) / f.max, fm.FP32) for a in (adn.abs(), aup.abs())]
    s_g = gv(s_full)[:, :1]
    sk_g = gv(sk.expand(z.shape) if sk.shape != z.shape else sk)[:, :1]
    scale_flip = (sk_g != s_g).squeeze(-1)
    scale_ok = bool(((sk_g == s_g) | (sk_g == s_alt[0]) | (sk_g == s_alt[1])).all())
    cdn, cup = fm.neighbors(cr, f)
    one_step = bool(((ck == cr) | (ck == cdn) | (ck == cup)).all())
    diff = ck != cr
    n_codes = int(diff.sum())
    unit_flip = (gv(diff.to(F64)).sum(-1) > 0) | scale_flip
    q_unit = (p_scale + gv(q_elem).sum(-1)).clamp(max=1.0)
    G = q_unit.numel()
    mu = float(q_unit.sum())
    t = math.log(1 / delta)
    budget = mu + math.sqrt(2 * mu * t) + t / 3
    n_units = int(unit_flip.sum())
    cert = _rep("certified", "check_quantized", "pass" if (one_step and scale_ok) else "fail", A_CERT,
                one_step=one_step, scale_ok=scale_ok, code_diffs=n_codes, scale_flips=int(scale_flip.sum()))
    stat = _rep("statistical", "check_quantized", "inconclusive" if G < 64 else ("pass" if n_units <= budget else "fail"),
                ["A1", A3], G=G, flipped_units=n_units, expected=mu, budget=budget,
                expected_scale_flips=float(p_scale.sum()), scale_flips=int(scale_flip.sum()), code_diffs=n_codes)
    return dict(certified=_rep("certified", "check", cert["verdict"], A_CERT, checks=[cert]),
                statistical=_rep("statistical", "check", stat["verdict"], ["A1", A3], checks=[stat]),
                ratio=n_units / max(budget, 1e-9), Z=None)

