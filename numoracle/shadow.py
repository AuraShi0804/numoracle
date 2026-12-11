"""Shadow tensors: exact value plus an error model of what a CORRECT low-precision kernel may deviate.

Representation (main spec, Addendum 1 B, Addendum 3 section 1, Addendum 4):
  v            exact value of the intended computation (float64)
  D >= 0       deterministic (possibly biased) error bound
  dorig        A5.3: event provenance folded into D; ev() = orig() union dorig
  fixed_inputs construction-time mode, preserved by operations (A5.5)
  comps        dict key -> Comp; key = frozenset of axes along which this random component is the SAME random
               variable (exactly shared); key = {} is a private component. A Comp holds
               P   sub-Gaussian proxy,  Vu variance bound under the uniform model (A1+A2),
               Vw  worst-case second moment (A1 only),  W worst-case absolute bound (|r_S| <= W always),
               ctr  axes of the key that are only "contraction shared" (matmul; Addendum 2 design effect),
               orig ids of the rounding/quantization op instances it contains (Addendum 4 section 2),
               mult largest number of positions along an axis holding the same random variable (Addendum 4 section 4),
               ptag permutation tag per axis (elements moved along that axis, Addendum 4 section 4),
               incidence a global event-support cap after quotienting out the key axes,
               position a token for the whole coordinate-to-event support map.
Claim maintained by every op: kernel output o = v + d + sum_S r_S, |d| <= D, r_S zero-mean, proxy P_S.

Assumptions (the paper's A1-A4, Section 3.3; stated once, used by every rule):
  A1 (rounding model): in the model execution each ordinary rounding of z to f is z + xi with |xi| at most half the
     spacing of f at z (half the subnormal spacing below the normal range) and E[xi | all earlier errors] = 0, in the
     program order of the reference (op ids). Semantic casts, quantizer scale computations and terminal stores are
     deterministic round-to-nearest. Rules use the envelope q = u_f(|v| + E_hp) + eta_f, which covers half a spacing.
     Gradual underflow is assumed (no flush to zero).
  A2: library calls stay within their profile; hardware accumulators follow their calibrated model.
  A3: no overflow and every domain condition holds over [v - E_hp, v + E_hp]; otherwise the element is
     uncertified and the checks report inconclusive.
  A4: float64 evaluation of v and B is covered by B_impl = (1 + 2^-15) B + 2^-40 |v|.
The statistical (diagnostic) layer additionally uses S1-S3 (see check.py); Vu assumes generic positions (S3).
Tests must draw inputs from continuous distributions, or build the reference and check with fixed_inputs=True
(Addendum 4 section 6), which drops A1's zero mean from the certified layer.

Error size used inside every rule (Addendum 4 section 1): E_hp = D + min(Wt, lam_i R) with lam_i = 9 (D + Wt with
fixed_inputs). Event G = {|e| <= E_hp at every intermediate element} has P(not G) <= M_int 2 exp(-lam_i^2/2).
"""
import builtins as _bi
import contextlib
import itertools
import math
import warnings

import torch

from . import formats as fm

F64 = torch.float64
DELTA = 1e-6
FP32 = fm.FP32

# ---------------------------------------------------------------------- configuration (Addendum 4 flags)
CFG = dict(
    ordered_products=True,    # section 2: exact decomposition for ordered operands (off = Addendum 3 product rule)
    quadrature=True,          # section 3: components with disjoint origins add in quadrature (off = correlation-safe)
    fixed_inputs=False,       # section 6: drop A1 (E_hp = D + Wt)
    profile="accurate",       # section 5: math-library profile, "accurate" | "triton_fast"
    acc_mode="rn",            # section 5: accumulation mode, "rn" | ("rz", blk)
    lam_i=9.0,                # section 1
    force_ordered=False,      # regression test 9.2 negative control only: apply rule (i) even when ids overlap
    ablate_naive_independence=False,  # ABLATION ONLY – UNSOUND; never enable in production
)


@contextlib.contextmanager
def options(**kw):
    """Temporarily change CFG, e.g. `with options(fixed_inputs=True): ...`."""
    old = {k: CFG[k] for k in kw}
    for k in kw:
        assert k in CFG, k
    CFG.update(kw)
    try:
        yield CFG
    finally:
        CFG.update(old)


class math_profile:
    """numoracle.math_profile("accurate" | "triton_fast"): set the profile globally, or use as a context manager."""

    def __init__(self, name):
        assert name in ("accurate", "triton_fast"), name
        self.old = CFG["profile"]
        CFG["profile"] = name

    def __enter__(self):
        return self

    def __exit__(self, *a):
        CFG["profile"] = self.old


_IDS = itertools.count(1)
_TAGS = itertools.count(1)


def new_id():
    """Fresh op id (program order)."""
    return next(_IDS)


def new_tag():
    return next(_TAGS)


def lam_N(N, delta=DELTA):
    """Final-check multiplier lam = sqrt(2 ln(8 N / delta)) (A5.8 supersedes Addendum 4's printed 4N). One pre-store tail
    event per output element, of probability exp(1/2) delta / (4 N) (terminal-store lemma, t = sqrt(lam^2 - 1)), covers
    both certified checks check_max and check_rounded; together with delta/2 for the propagation event G the total is
    delta/2 + exp(1/2) delta/4 < delta."""
    return math.sqrt(2 * math.log(8 * _bi.max(1, N) / delta))


def p_not_G(M_int):
    """P(not G) <= M_int * 2 exp(-lam_i^2 / 2)."""
    return M_int * 2 * math.exp(-CFG["lam_i"] ** 2 / 2)


def _nan_inf(D):
    return torch.where(torch.isnan(D), torch.full_like(D, math.inf), D)


# ---------------------------------------------------------------------- components
class Comp:
    """One random error component (see module docstring)."""
    __slots__ = ("P", "Vu", "Vw", "W", "ctr", "orig", "mult", "ptag", "incidence", "position")

    def __init__(self, P, Vu, Vw, W, ctr=frozenset(), orig=frozenset(), mult=None, ptag=None,
                 incidence=1, position=None):
        self.P, self.Vu, self.Vw, self.W = P, Vu, Vw, W
        self.ctr, self.orig = frozenset(ctr), frozenset(orig)
        self.mult = dict(mult or {})
        self.ptag = dict(ptag or {})
        self.incidence = incidence
        self.position = new_tag() if position is None else position

    def fields(self):
        return self.P, self.Vu, self.Vw, self.W

    def like(self, P, Vu, Vw, W):
        return Comp(P, Vu, Vw, W, self.ctr, self.orig, self.mult, self.ptag, self.incidence, self.position)

    def map(self, fn):
        return self.like(fn(self.P), fn(self.Vu), fn(self.Vw), fn(self.W))

    def scaled(self, a):
        """Linear map with per-element coefficient a: sqrt(P), sqrt(V), W scale by |a|."""
        a = a.abs()
        a2 = a * a
        return self.like(self.P * a2, self.Vu * a2, self.Vw * a2, self.W * a)

    def remap_axes(self, fn):
        """fn(axis) -> new axis or None (dropped)."""
        mult, ptag = {}, {}
        for d, m in self.mult.items():
            n = fn(d)
            if n is not None:
                mult[n] = _bi.max(mult.get(n, 1), m)
        for d, t in self.ptag.items():
            n = fn(d)
            if n is not None:
                ptag[n] = t
        self.mult, self.ptag = mult, ptag
        return self


def _mult_union(c1, c2):
    """Multiplicity of the component that combines c1 and c2 (Lemma mult: an event occurs at most m[d] times along a
    line of axis d). If they share rounding events (overlapping orig) and place them by different position maps along
    d (different perm tags, an absent tag being the identity map), one event can occur at up to m1 + m2 positions;
    with the same map, its positions are those of either operand, so max(m1, m2) bounds them."""
    shared = bool(c1.orig & c2.orig)
    mult = {}
    for d in set(c1.mult) | set(c2.mult) | set(c1.ptag) | set(c2.ptag):
        m1, m2 = c1.mult.get(d, 1), c2.mult.get(d, 1)
        m = m1 + m2 if shared and c1.ptag.get(d) != c2.ptag.get(d) else _bi.max(m1, m2)
        if m != 1:
            mult[d] = m
    return mult


def _ptag_union(c1, c2):
    """Perm tags of a combined component: kept where both agree, a fresh tag where the position maps differ."""
    ptag = {}
    for d in set(c1.ptag) | set(c2.ptag):
        t1, t2 = c1.ptag.get(d), c2.ptag.get(d)
        ptag[d] = t1 if t1 == t2 else new_tag()
    return ptag


def _incidence_union(c1, c2):
    """A primitive event occurs in at most M distinct tuples of the NON-key axes.

    This global invariant survives projection by reduction/contraction, unlike a
    per-line multiplicity: transpose/where can put an event in two different rows
    while placing it only once on each original row and column. A non-key reduction
    has at most M appearances of an event, so Cauchy--Schwarz justifies M * sum(P).
    Shared axes use the coherent rule and do not count towards M.

    Equal position tokens certify equal support envelopes (coefficients and masks
    may differ). Different maps of overlapping origins require the union bound on
    support cardinalities. Disjoint origins require only their maximum. Every
    coordinate-changing operation must update position, including integer indexing.
    """
    same = c1.position == c2.position
    m = (c1.incidence + c2.incidence if c1.orig & c2.orig and not same
         else _bi.max(c1.incidence, c2.incidence))
    return m, c1.position if same else new_tag()


def _merge(c1, c2):
    """Same key, same element (Addendum 4 section 3): disjoint origins add in quadrature (P, V add); overlapping origins
    combine correlation-safely (sqrt(P), sqrt(V) add). W adds, orig becomes the union, mult follows _mult_union."""
    if CFG["quadrature"] and not (c1.orig & c2.orig):
        f = lambda x, y: x + y
    else:
        f = lambda x, y: (x.sqrt() + y.sqrt()) ** 2
    incidence, position = _incidence_union(c1, c2)
    return Comp(f(c1.P, c2.P), f(c1.Vu, c2.Vu), f(c1.Vw, c2.Vw), c1.W + c2.W, c1.ctr & c2.ctr, c1.orig | c2.orig,
                _mult_union(c1, c2), _ptag_union(c1, c2), incidence, position)


def _put(d, key, c):
    key = frozenset(key)
    c.ctr = frozenset(c.ctr) & key
    c = _merge(d[key], c) if key in d else c
    # No event can occupy more quotient coordinates than the tensor contains.
    c.incidence = _bi.min(c.incidence, _bi.max(1, math.prod(n for a, n in enumerate(c.P.shape) if a not in key)))
    d[key] = c


def _groups(comps):
    """Connected components of 'orig sets overlap' (one group of all components if quadrature is off)."""
    cs = list(comps)
    if CFG["ablate_naive_independence"]:
        # ABLATION ONLY – UNSOUND: deliberately ignore overlapping origins.
        return [[c] for c in cs]
    if not CFG["quadrature"]:
        return [cs] if cs else []
    groups = []
    for c in cs:
        hit = [g for g in groups if any(c.orig & o.orig for o in g)]
        merged = [c]
        for g in hit:
            merged += g
            groups.remove(g)
        groups.append(merged)
    return groups


def _group_sum(groups, field, like):
    """sum over groups (sum over S in group of sqrt(field_S))^2."""
    tot = torch.zeros_like(like)
    for g in groups:
        s = torch.zeros_like(like)
        for c in g:
            s = s + getattr(c, field).sqrt()
        tot = tot + s * s
    return tot


class Shadow:
    """Exact value + deterministic bound + keyed random components (see module docstring)."""

    def __init__(self, v, D=None, comps=None, fmt=None, pre=None, deff=None, m_int=0, *,
                 parents=(), fold=False, dorig=frozenset(), fixed_inputs=None, no_finite_bound=False):
        self.v = torch.as_tensor(v, dtype=F64)
        self.D = torch.zeros_like(self.v) if D is None else torch.as_tensor(D, dtype=F64).expand(self.v.shape)
        self.comps = {} if comps is None else comps
        self.fmt = None if fmt is None else fm.get(fmt)
        self.pre = pre
        self.deff = {} if deff is None else deff
        self.flipq = None
        self.m_int = m_int
        modes = {x.fixed_inputs for x in parents}
        if len(modes) > 1:
            raise ValueError("cannot combine Shadows built with different fixed_inputs modes")
        inherited = next(iter(modes)) if modes else CFG["fixed_inputs"]
        self.fixed_inputs = bool(inherited if fixed_inputs is None else fixed_inputs)
        if modes and self.fixed_inputs != inherited:
            raise ValueError("fixed_inputs differs from the parent Shadow construction mode")
        self.dorig = frozenset(dorig).union(*(x.ev() if fold else x.dorig for x in parents))
        self.no_finite_bound = bool(no_finite_bound or any(x.no_finite_bound for x in parents))

    # ------------------------------------------------------------------ derived quantities
    @property
    def shape(self):
        return tuple(self.v.shape)

    @property
    def ndim(self):
        return self.v.ndim

    def numel(self):
        return self.v.numel()

    @property
    def ncomp(self):
        return _bi.max(1, len(self.comps))

    def orig(self):
        o = frozenset()
        for c in self.comps.values():
            o |= c.orig
        return o

    def ev(self):
        """A5.3: all error provenance, including events whose effects now live in D."""
        return self.orig() | self.dorig

    def mode(self, fixed_inputs=None):
        """Use the construction mode; explicit mismatches are errors (A5.5)."""
        if fixed_inputs is not None and bool(fixed_inputs) != self.fixed_inputs:
            raise ValueError("fixed_inputs does not match the Shadow construction mode")
        return self.fixed_inputs

    def R(self):
        """R = sqrt(sum over orig-overlap groups of (sum over S in group of sqrt(P_S))^2) (Addendum 4 section 3)."""
        return _group_sum(_groups(self.comps.values()), "P", self.v).sqrt()

    def Wt(self):
        """Wt = sum over components of W_S."""
        out = torch.zeros_like(self.v)
        for c in self.comps.values():
            out = out + c.W
        return out

    def Vt(self, model="uniform"):
        """V_tot = sum over groups (sum over S in group of sqrt(V_S))^2, V = Vu ("uniform") or Vw ("worst")."""
        return _group_sum(_groups(self.comps.values()), "Vu" if model == "uniform" else "Vw", self.v)

    def E_hp(self):
        """E_hp = D + min(Wt, lam_i R) (D + Wt with fixed_inputs)."""
        if self.fixed_inputs:
            return self.D + self.Wt()
        return self.D + torch.minimum(self.Wt(), CFG["lam_i"] * self.R())

    def bound(self, N=None, delta=DELTA, fixed_inputs=None):
        """Certified bound B = D + min(Wt, lam R), lam = sqrt(2 ln(8N/delta)); B = D + Wt with fixed inputs."""
        fixed = self.mode(fixed_inputs)
        if fixed:
            return self.D + self.Wt()
        return self.D + torch.minimum(self.Wt(), lam_N(self.numel() if N is None else N, delta) * self.R())

    def exact_axes(self):
        """Axes along which some component with P > 0 is exactly shared (contraction-only axes without
        design-effect info are treated as exact)."""
        ax = set()
        for k, c in self.comps.items():
            if bool((c.P > 0).any()):
                ax |= set(k - c.ctr)
                ax |= {a for a in c.ctr if a not in self.deff}
        return ax

    def ctr_axes(self):
        ax = set()
        for k, c in self.comps.items():
            if bool((c.P > 0).any()):
                ax |= {a for a in c.ctr if a in self.deff}
        return ax - self.exact_axes()

    def stripped(self):
        s = Shadow(self.v, self.D, self.comps, self.fmt, None, self.deff, self.m_int, parents=(self,))
        s.flipq = self.flipq
        return s

    def __repr__(self):
        keys = ", ".join("{" + ",".join(map(str, sorted(k))) + "}" for k in self.comps)
        return f"Shadow(shape={self.shape}, fmt={self.fmt and self.fmt.name}, comps=[{keys}])"

    # ------------------------------------------------------------------ sugar
    def __getitem__(self, idx):
        return getitem(self, idx)

    def reshape(self, *shape):
        return reshape(self, shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape)

    view = reshape

    def permute(self, *dims):
        return permute(self, dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims)

    def transpose(self, d0, d1):
        return transpose(self, d0, d1)

    def contiguous(self):
        return self

    @property
    def mT(self):
        return transpose(self, -1, -2)


def shadow(x):
    """shadow(x): v = x.double(); D = P = V = 0, empty orig (inputs are exact as given)."""
    return Shadow(torch.as_tensor(x).to(F64))


def const(val, like=None):
    t = torch.as_tensor(val, dtype=F64)
    return Shadow(t if like is None else t.expand(like.shape).clone(),
                  fixed_inputs=None if like is None else like.fixed_inputs)


def _as_shadow(x):
    return x if isinstance(x, Shadow) else Shadow(torch.as_tensor(x, dtype=F64))


def _to(x, dev):
    """Shadow x with every tensor moved to device dev (constants are built on the CPU)."""
    if x.v.device == dev:
        return x
    mv = lambda t: t.to(dev)
    comps = {k: c.map(mv) for k, c in x.comps.items()}
    out = Shadow(mv(x.v), mv(x.D), comps, x.fmt, None if x.pre is None else _to(x.pre, dev),
                 {a: {k: (mv(t) if torch.is_tensor(t) else t) for k, t in i.items()} for a, i in x.deff.items()}, x.m_int, parents=(x,))
    if x.flipq is not None:
        out.flipq = mv(x.flipq)
    return out


def _align(*xs):
    """Move all operands to the first non-CPU device among them."""
    modes = {x.fixed_inputs for x in xs if isinstance(x, Shadow)}
    if len(modes) > 1:
        raise ValueError("cannot combine Shadows built with different fixed_inputs modes")
    mode = next(iter(modes)) if modes else CFG["fixed_inputs"]
    xs = [x if isinstance(x, Shadow) else Shadow(torch.as_tensor(x, dtype=F64), fixed_inputs=mode) for x in xs]
    dev = next((x.v.device for x in xs if x.v.device.type != "cpu"), xs[0].v.device)
    return [_to(x, dev) for x in xs]


def _mint(*xs, out=0):
    return _bi.sum(x.m_int for x in xs) + out


# ---------------------------------------------------------------------- rounding
def round_to(s, out):
    """Rounding of z to format f (revised A5.1 / Addendum 4): c = u_f(|v| + E_hp) + eta_f; a new PRIVATE component with a
    fresh id: P = c^2, W = c, Vw = c^2, Vu = ulp_f(|v| + E_hp)^2/12. Exposes S.pre (the shadow of z)."""
    if out is None:
        return s
    f = fm.get(out)
    A = s.v.abs() + s.E_hp()
    fin = torch.isfinite(A)
    A0 = torch.where(fin, A, torch.zeros_like(A))
    c = torch.where(fin, f.u * A0 + f.eta, torch.where(torch.isfinite(s.v), torch.full_like(A, math.inf), torch.zeros_like(A)))
    vu = torch.where(fin, fm.ulp(A0, f) ** 2 / 12, c * c)
    comps = dict(s.comps)
    _put(comps, frozenset(), Comp(c * c, vu, c * c, c, orig={new_id()}))
    # A3 (no overflow, audit F4): where the value may leave the finite range of f, there is no finite certificate.
    # D = inf makes these elements (and everything computed from them) uncertified, so checks report inconclusive.
    D = torch.where(fin & (A0 > f.max), torch.full_like(s.D, math.inf), s.D)
    return Shadow(s.v, D, comps, f, s.stripped(), s.deff, s.m_int + s.numel(), parents=(s,))


def cast(x, fmt, semantic=False):
    """A5.4 semantic RN: preserve input components; charge both rounding half-spacings to D.

    Unlike an ordinary cast, the specification value is RN(v). Overflow has no finite
    certificate and fails closed at checking time. No optional boundary tightening is used.
    """
    x = _as_shadow(x)
    if not semantic:
        return round_to(x, fmt)
    f = fm.get(fmt)
    r, _, _, dist = fm.boundary_info(x.v, f)
    A = x.v.abs() + x.E_hp()
    overflow = bool((~torch.isfinite(A) | (A > f.max)).any())
    D = x.D + fm.ulp(A, f) / 2 + fm.ulp(x.v.abs(), f) / 2
    D = torch.where(torch.isfinite(A) & (A <= f.max), D, torch.full_like(D, math.inf))
    out = Shadow(r, D, dict(x.comps), f, x.stripped(), x.deff, x.m_int,
                 parents=(x,), fold=True, no_finite_bound=overflow)
    out.flipq = flip_prob(dist, x.D, x.R() ** 2)
    return out


def flip_prob(dist, D, P):
    """Addendum 1 C4: q = 1 if dist <= D, else min(1, 2 exp(-(dist - D)^2 / (2 P)))."""
    with torch.no_grad():
        ex = torch.where(P > 0, 2 * torch.exp(-((dist - D).clamp_min(0) ** 2) / (2 * P.clamp_min(1e-300))), torch.zeros_like(P))
    return torch.where(dist <= D, torch.ones_like(dist), ex.clamp(max=1.0))


# ---------------------------------------------------------------------- broadcasting
def _bcast(x, shape):
    """Broadcast x to shape. Broadcasting an operand along axis d (size 1 -> n) adds d to the key of every one of its
    components, private ones included (Addendum 3, section 2). Returns (v, D, comps, deff)."""
    shape = tuple(shape)
    off = len(shape) - x.ndim
    xs = (1,) * off + x.shape
    bax = {i for i in range(len(shape)) if xs[i] == 1 and shape[i] != 1}
    ex = lambda t: t.reshape(xs).expand(shape)
    comps = {}
    for k, c in x.comps.items():
        nk = frozenset({a + off for a in k} | bax)
        nc = c.map(ex).remap_axes(lambda a: a + off)
        nc.ctr = frozenset(a + off for a in c.ctr)
        if x.shape != shape:
            nc.position = ("broadcast", c.position, x.shape, shape)
        _put(comps, nk, nc)
    deff = x.deff if x.shape == shape else {}
    return ex(x.v), ex(x.D), comps, deff


def expand(x, shape):
    """expand = broadcasting (keys gain every broadcast axis)."""
    v, D, comps, deff = _bcast(x, shape)
    out = Shadow(v, D, comps, x.fmt, None, deff, x.m_int, parents=(x,))
    if x.pre is not None:
        out.pre = expand(x.pre, shape)
    return out


def _moved_mult(lists):
    """Addendum 4 section 4: operands whose components overlap in orig but carry different perm tags on an axis d
    hold the same random variable at moved positions: their components get mult[d] = mult_a[d] + mult_b[d]."""
    for i in range(len(lists)):
        for j in range(i + 1, len(lists)):
            for ca in lists[i]:
                for cb in lists[j]:
                    if not (ca.orig & cb.orig):
                        continue
                    for d in set(ca.ptag) | set(cb.ptag):
                        if ca.ptag.get(d) != cb.ptag.get(d):
                            m = ca.mult.get(d, 1) + cb.mult.get(d, 1)
                            ca.mult[d] = _bi.max(ca.mult.get(d, 1), m)
                            cb.mult[d] = _bi.max(cb.mult.get(d, 1), m)


def _elementwise(ops, v, D, out, m_int, *, parents=(), fold=False):
    """ops: list of (broadcast comps, coefficient tensor, deff). Applies first-order coefficients to every component;
    same keys from different operands are merged (quadrature / correlation-safe); then rounds to out."""
    scaled = []
    deff = {}
    for comps_x, coef, deff_x in ops:
        scaled.append([(k, c.scaled(coef)) for k, c in comps_x.items()])
        deff.update(deff_x)
    _moved_mult([[c for _, c in lst] for lst in scaled])
    comps = {}
    for lst in scaled:
        for k, c in lst:
            _put(comps, k, c)
    res = Shadow(v, _nan_inf(D), comps, None, None, deff, m_int + v.numel(), parents=parents, fold=fold)
    return round_to(res, out)


def _prep(a, b):
    a, b = _align(a, b)
    shape = torch.broadcast_shapes(a.shape, b.shape)
    return a, b, shape, _bcast(a, shape), _bcast(b, shape)


def _order(a, b):
    """Addendum 4 section 2: 'a' if a's ev ids precede b's (or a is exact), 'b' for the reverse,
    None for shared or interleaved ids (or when ordered products are switched off)."""
    if CFG["force_ordered"]:
        return "a"
    if not CFG["ordered_products"]:
        return None
    oa, ob = a.ev(), b.ev()
    if oa & ob:
        return None
    if not oa:
        return "a"
    if not ob:
        return "b"
    if _bi.max(oa) < _bi.min(ob):
        return "a"
    if _bi.max(ob) < _bi.min(oa):
        return "b"
    return None


# ---------------------------------------------------------------------- elementwise binary ops
def add(a, b, out=FP32):
    """add(a, b): v = va + vb; D = Da + Db; components merged; round to out."""
    a, b, sh, (va, Da, ca, fa), (vb, Db, cb, fb) = _prep(a, b)
    one = torch.ones_like(va)
    return _elementwise([(ca, one, fa), (cb, one, fb)], va + vb, Da + Db, out, _mint(a, b), parents=(a, b))


def sub(a, b, out=FP32):
    """sub(a, b): v = va - vb; D = Da + Db; components merged; round to out."""
    a, b, sh, (va, Da, ca, fa), (vb, Db, cb, fb) = _prep(a, b)
    one = torch.ones_like(va)
    return _elementwise([(ca, one, fa), (cb, one, fb)], va - vb, Da + Db, out, _mint(a, b), parents=(a, b))


def mul(a, b, out=FP32):
    """mul(a, b), Addendum 4 section 2. Ordered, a earlier: a's components x |vb|, b's x (|va| + E_hp(a)),
    D = Da|vb| + (|va| + E_hp(a))Db (exact identity, no second-order term); b earlier: symmetric. Otherwise (shared or
    interleaved ids): a's x |vb|, b's x |va|, D = Da|vb| + |va|Db + E_hp(a)E_hp(b). Then round to out."""
    a, b, sh, (va, Da, ca, fa), (vb, Db, cb, fb) = _prep(a, b)
    o = _order(a, b)
    Ea, Eb = a.E_hp().expand(sh), b.E_hp().expand(sh)
    if o == "a":
        coef_a, coef_b = vb.abs(), va.abs() + Ea
        D = Da * vb.abs() + (va.abs() + Ea) * Db
    elif o == "b":
        coef_a, coef_b = vb.abs() + Eb, va.abs()
        D = va.abs() * Db + Da * (vb.abs() + Eb)
    else:
        coef_a, coef_b = vb.abs(), va.abs()
        D = Da * vb.abs() + va.abs() * Db + Ea * Eb
    return _elementwise([(ca, coef_a, fa), (cb, coef_b, fb)], va * vb, D, out, _mint(a, b), parents=(a, b), fold=o is None)


def div(a, b, out=FP32, lib=None):
    """div(a, b), Addendum 4 section 2: unbounded if |vb| <= E_hp(b); else a's components x 1/|vb|, b's x |va|/vb^2,
    D = Da/|vb| + |va|Db/vb^2 + [E_hp(a)E_hp(b) + |va|E_hp(b)^2/|vb|] / (|vb|(|vb| - E_hp(b))). Then the ordinary
    rounding, or under the "triton_fast" profile (fp32 output only; other outputs are rejected) 4u sup|a/b| +
    max(eta, 2^-96) into D (A5.10), with D = inf where that fp32 quotient may overflow (A3)."""
    a, b, sh, (va, Da, ca, fa), (vb, Db, cb, fb) = _prep(a, b)
    Ea, Eb = a.E_hp().expand(sh), b.E_hp().expand(sh)
    avb = vb.abs()
    unb = avb <= Eb
    s = torch.where(unb, torch.ones_like(avb), avb)
    v = va / vb
    gap = torch.where(unb, torch.ones_like(avb), avb - Eb)
    D = Da / s + va.abs() * Db / s ** 2 + (Ea * Eb + va.abs() * Eb ** 2 / s) / (s * gap)
    D = torch.where(unb, torch.full_like(D, math.inf), D)
    zero = torch.zeros_like(s)
    prof = lib or CFG["profile"]
    if prof == "triton_fast" and (out is None or fm.get(out) is not FP32):
        # The fast-division envelope models Triton's div.full.f32 result; a further rounding to another format (or an
        # unrounded quotient) is not modelled. Round the fp32 quotient explicitly instead.
        raise ValueError(f"div: the triton_fast profile supports only fp32 output, not {out!r}; "
                         "use round_to(div(a, b, 'fp32', lib='triton_fast'), out)")
    fast = prof == "triton_fast"
    if fast:
        supq = (va.abs() + Ea) / gap
        D = D + 4 * FP32.u * supq + _lib_abs_floor("div", prof, FP32)
        # A3 (no overflow): where the fp32 quotient may exceed the largest finite value, there is no finite certificate.
        A = supq + 4 * FP32.u * supq + _lib_abs_floor("div", prof, FP32)
        D = torch.where(torch.isfinite(A) & (A > FP32.max), torch.full_like(D, math.inf), D)
    res = _elementwise([(ca, torch.where(unb, zero, 1 / s), fa), (cb, torch.where(unb, zero, va.abs() / s ** 2), fb)],
                       v, D, None if fast else out, _mint(a, b), parents=(a, b), fold=True)
    if fast:
        res.fmt = FP32
    return res


def where(mask, a, b):
    """where(mask, a, b): select v, D and every component per element (keys = union; missing components are 0)."""
    a, b = _align(a, b)
    mask = torch.as_tensor(mask, dtype=torch.bool).to(a.v.device)
    shape = torch.broadcast_shapes(mask.shape, a.shape, b.shape)
    va, Da, ca, _ = _bcast(a, shape)
    vb, Db, cb, _ = _bcast(b, shape)
    m = mask.expand(shape)
    comps = {}
    z = torch.zeros(shape, dtype=F64, device=va.device)
    for k in set(ca) | set(cb):
        x, y = ca.get(k), cb.get(k)
        fx = x.fields() if x else (z,) * 4
        fy = y.fields() if y else (z,) * 4
        ref = x or y
        c = Comp(*[torch.where(m, p, q) for p, q in zip(fx, fy)], ctr=(x.ctr if x else frozenset(k)) & (y.ctr if y else frozenset(k)),
                 orig=(x.orig if x else frozenset()) | (y.orig if y else frozenset()), mult=ref.mult, ptag=ref.ptag,
                 incidence=ref.incidence, position=ref.position)
        if x and y:
            # Each position takes one operand's random variable, but an event that a and b hold at different
            # positions (moved by roll, flip, an offset slice, ...) can be selected at both: audit F1.
            c.mult, c.ptag = _mult_union(x, y), _ptag_union(x, y)
            c.incidence, c.position = _incidence_union(x, y)
        _put(comps, k, c)
    fmt = a.fmt if a.fmt == b.fmt else None
    out = Shadow(torch.where(m, va, vb), torch.where(m, Da, Db), comps, fmt, m_int=_mint(a, b), parents=(a, b))
    if a.pre is not None and b.pre is not None:
        out.pre = where(mask, a.pre, b.pre)
    return out


def masked_fill(x, mask, value):
    """masked_fill with a constant: v = value, D = P = V = W = 0 there."""
    return where(mask, const(value, like=x), x)


# ---------------------------------------------------------------------- unary functions (Addendum 4 section 5)
SQ2PI = math.sqrt(2 / math.pi)


def _gelu_tanh(t):
    return 0.5 * t * (1 + torch.tanh(SQ2PI * (t + 0.044715 * t ** 3)))


def _gelu_tanh_d(t):
    th = torch.tanh(SQ2PI * (t + 0.044715 * t ** 3))
    return 0.5 * (1 + th) + 0.5 * t * (1 - th * th) * SQ2PI * (1 + 3 * 0.044715 * t * t)


def _phi(t):
    return torch.exp(-0.5 * t * t) / math.sqrt(2 * math.pi)


def _Phi(t):
    return 0.5 * (1 + torch.erf(t / math.sqrt(2)))


_sig = torch.sigmoid
# name: (f, f', M2(lo, hi) = sup over I of |f''|, domain)
_UNARY = {
    "exp": (torch.exp, torch.exp, lambda lo, hi: torch.exp(hi), "all"),
    "log": (torch.log, lambda t: 1 / t, lambda lo, hi: lo ** -2, "pos"),
    "sqrt": (torch.sqrt, lambda t: 0.5 / torch.sqrt(t), lambda lo, hi: 0.25 * lo ** -1.5, "nonneg"),
    "rsqrt": (torch.rsqrt, lambda t: 0.5 * t ** -1.5, lambda lo, hi: 0.75 * lo ** -2.5, "pos"),
    "tanh": (torch.tanh, lambda t: 1 - torch.tanh(t) ** 2, 0.77, "all"),
    "sigmoid": (_sig, lambda t: _sig(t) * (1 - _sig(t)), 0.097, "all"),
    "erf": (torch.erf, lambda t: 2 / math.sqrt(math.pi) * torch.exp(-t * t), 0.97, "all"),
    "softplus": (torch.nn.functional.softplus, _sig, 0.25, "all"),
    "silu": (lambda t: t * _sig(t), lambda t: _sig(t) * (1 + t * (1 - _sig(t))), 0.5, "all"),
    "gelu_tanh": (_gelu_tanh, _gelu_tanh_d, 1.0, "all"),
    "gelu_erf": (lambda t: t * _Phi(t), lambda t: _Phi(t) + t * _phi(t), 1.0, "all"),
}
FAST = {"exp", "sigmoid", "silu", "log", "sqrt", "rsqrt"}          # tl.* lowerings covered by "triton_fast"
CORRECTLY_ROUNDED = {"sqrt"}                                     # "accurate": IEEE sqrt uses the ordinary rounding
ETA_FTZ = 2.0 ** -126
LIB_ABS_FLOOR = 2.0 ** -96                                # A5.10: library saturation/hidden-overflow tails


def _lib_abs_floor(name, prof, out=FP32):
    """A5.10 deterministic absolute allowance, shared by unary LIB terms and fast division."""
    eta = ETA_FTZ if prof == "triton_fast" and (name in FAST or name == "div") else fm.get(out).eta
    return _bi.max(eta, LIB_ABS_FLOOR)


def _lib_point_bound(name, x, prof, u):
    """Per-point library error bound (without eta)."""
    f = _UNARY[name][0]
    if prof == "triton_fast" and name in FAST:
        if name == "exp":
            return u * torch.exp(x) * (4 + 2 * x.abs())
        if name == "sigmoid":
            return u * _sig(x) * (12 + 2 * x.abs())
        if name == "silu":
            return u * (x * _sig(x)).abs() * (13 + 2 * x.abs())
        if name == "log":
            return u * (4 * torch.log(x).abs() + 4)
        return 4 * u * f(x).abs()
    if name in ("gelu_tanh", "gelu_erf"):
        return 8 * u * x.abs()
    return 4 * u * f(x).abs()


def _extremum(fn, lo, hi):
    g = torch.linspace(lo, hi, 20001, dtype=F64)
    return float(g[fn(g).argmax()])


_SILU_X = _extremum(lambda x: (x * _sig(x)).abs(), -10.0, 0.0)                            # -1.2785
_SILU_FAST_X = _extremum(lambda x: (x * _sig(x)).abs() * (13 + 2 * x.abs()), -10.0, 0.0)
_EXTREMA = {("silu", "accurate"): [_SILU_X], ("silu", "triton_fast"): [_SILU_FAST_X]}


def unary(name, x, out=FP32, lib=None):
    """Unary f (Addendum 4 section 5). E1 = E_hp(input), I = [v1 - E1, v1 + E1] (unbounded if I leaves the domain).
    v = f(v1); every component scales by |f'(v1)|; D = |f'(v1)| D1 + 0.5 M2 E1^2 + LIB_f, M2 = sup_I |f''|;
    LIB_f = sup_I (profile bound) + max(eta_out, 2^-96) is deterministic (A5.10), including the library's final rounding (no
    separate rounding to out). "accurate": k = 4, m_f = |f| (gelu: k = 8, m_f = |x|); sqrt is correctly rounded
    (ordinary rounding rule). "triton_fast": exp u e^x (4 + 2|x|), sigmoid u s(x)(12 + 2|x|), silu u|silu|(13 + 2|x|),
    log u(4|log x| + 4), sqrt/rsqrt 4u|f|, eta = 2^-126 (flush to zero); these fast lowerings return fp32, so other
    output formats are rejected. A3: where the result may exceed the output format's largest finite value
    (|f(v1)| + E_hp > max), D = inf and the element is uncertified."""
    f, fp, M2f, dom = _UNARY[name]
    x = _as_shadow(x)
    prof = lib or CFG["profile"]
    fo = fm.get(out) if out is not None else FP32
    if prof == "triton_fast" and name in FAST and fo is not FP32:
        # The fast envelope and its 2^-126 floor model an fp32 result; a further rounding to fo is not modelled.
        raise ValueError(f"{name}: the triton_fast profile supports only fp32 output, not {fo.name}; "
                         f"round the fp32 result explicitly")
    v1 = x.v
    E1 = x.E_hp()
    lo, hi = v1 - E1, v1 + E1
    if dom == "pos":
        unb = lo <= 0
    elif dom == "nonneg":
        unb = (lo < 0) | ((lo == 0) & (E1 > 0))
    else:
        unb = torch.zeros_like(v1, dtype=torch.bool)
    safe = lambda t: torch.where(unb, torch.ones_like(t), t)
    lo_s, hi_s, v_s = safe(lo), safe(hi), safe(v1)
    with torch.no_grad():
        fv = f(v1)
        d1 = fp(v_s).abs()
        d1 = torch.where(torch.isnan(d1), torch.zeros_like(d1), d1)
        M2 = M2f(lo_s, hi_s) if callable(M2f) else torch.full_like(v1, M2f)
        second = torch.where(E1 > 0, 0.5 * M2 * E1 * E1, torch.zeros_like(E1))
    comps = {}
    for k, c in x.comps.items():
        _put(comps, k, c.scaled(d1))
    D = d1 * x.D + second
    rounded = prof == "accurate" and name in CORRECTLY_ROUNDED
    if not rounded:
        pts = [lo_s, v_s, hi_s] + [torch.where((lo_s <= e) & (e <= hi_s), torch.full_like(v1, e), v_s)
                                   for e in _EXTREMA.get((name, prof), [])]
        with torch.no_grad():
            lib = torch.stack([_lib_point_bound(name, p, prof, fo.u) for p in pts]).amax(0)
        lib = torch.where(torch.isfinite(fv), lib + _lib_abs_floor(name, prof, fo), torch.zeros_like(fv))
        D = D + lib
    D = torch.where(unb, torch.full_like(D, math.inf), _nan_inf(D))
    res = Shadow(fv, D, comps, None, None, x.deff, x.m_int + x.numel(), parents=(x,), fold=True)
    if rounded:
        return round_to(res, out)                      # round_to applies the same A3 overflow guard
    # A3 (no overflow): the library returns a value of format fo; where it may exceed the largest finite value, there is
    # no finite certificate. D = inf makes these elements (and everything computed from them) uncertified.
    A = fv.abs() + res.E_hp()
    res.D = torch.where(torch.isfinite(A) & (A > fo.max), torch.full_like(res.D, math.inf), res.D)
    res.fmt = fo
    return res


def exp(x, out=FP32, lib=None): return unary("exp", x, out, lib)
def log(x, out=FP32, lib=None): return unary("log", x, out, lib)
def sqrt(x, out=FP32, lib=None): return unary("sqrt", x, out, lib)
def rsqrt(x, out=FP32, lib=None): return unary("rsqrt", x, out, lib)
def tanh(x, out=FP32, lib=None): return unary("tanh", x, out, lib)
def sigmoid(x, out=FP32, lib=None): return unary("sigmoid", x, out, lib)
def erf(x, out=FP32, lib=None): return unary("erf", x, out, lib)
def gelu_tanh(x, out=FP32, lib=None): return unary("gelu_tanh", x, out, lib)
def gelu_erf(x, out=FP32, lib=None): return unary("gelu_erf", x, out, lib)
def silu(x, out=FP32, lib=None): return unary("silu", x, out, lib)
def softplus(x, out=FP32, lib=None): return unary("softplus", x, out, lib)


# ---------------------------------------------------------------------- reductions
def _drop_axis_fn(d, keepdim):
    if keepdim:
        return lambda a: None if a == d else a
    return lambda a: None if a == d else a - (a > d)


def _key_drop(key, fn):
    return frozenset(n for n in (fn(a) for a in key) if n is not None)


def _acc_comp(n, Shat, acc, extra_shape_like, phys=None):
    """A5.2 RN: c=u exp(nu)(Shat+n eta), P=nc^2, W=nc, D+=n eta.

    The exponential is finite in real arithmetic. Float64 overflow returns an infinite
    bound, never a wrapped/negative radius. RZ (tensor-core) accumulation is charged deterministically under the alignment model: (n + 2 ceil(n/blk)) 2u Shat
    plus 2n eta.
    n may be a broadcastable tensor of prefix lengths for cumsum.
    A3 (no overflow): every partial sum is bounded by exp(nu)(S + n eta) (RN) or S plus the charge computed from S (RZ),
    where S = phys bounds the magnitudes the hardware actually accumulates (default Shat; for a mean, the unscaled
    terms of the sum-then-scale implementation). Where that bound exceeds the accumulator's largest finite value the
    returned D term is inf, so the element is uncertified instead of being checked against a finite bound. The error
    bound itself is computed from Shat exactly as before.
    """
    f = fm.get(acc)
    nn = torch.as_tensor(n, dtype=F64, device=Shat.device)
    mode = CFG["acc_mode"]
    over = lambda A: torch.isfinite(A) & (A > f.max)
    Sp = Shat if phys is None else phys
    if mode != "rn":
        _, blk = mode
        if blk <= 0:
            raise ValueError("RZ block length must be positive")
        # Alignment model (A100 stress test, notebooks/tc_stress_colab.ipynb): within each block of blk products the
        # hardware aligns every product and the running sum to the largest term and truncates each, then truncates
        # the block sum. Each of these nn + 2*ceil(nn/blk) truncations loses less than one ulp of a value <= Shat.
        charge = (nn + 2 * torch.ceil(nn / blk)) * 2 * f.u * Shat + nn * 2 * f.eta
        reach = Sp + (nn + 2 * torch.ceil(nn / blk)) * 2 * f.u * Sp + nn * 2 * f.eta
        return None, torch.where(over(reach), torch.full_like(charge, math.inf), charge)
    nu = nn * f.u
    if bool((nu >= 1).any()):
        warnings.warn("n*u >= 1: the A5 accumulation bound is valid but very loose", RuntimeWarning, stacklevel=2)
    c = f.u * torch.exp(nu) * (Shat + nn * f.eta)
    c = torch.nan_to_num(c, nan=math.inf, posinf=math.inf)
    Dx = torch.zeros_like(extra_shape_like) + nn * f.eta
    Dx = torch.where(over(torch.exp(nu) * (Sp + nn * f.eta)), torch.full_like(Dx, math.inf), Dx)
    return Comp(nn * c * c, nn * (f.u * Shat) ** 2 / 3, nn * c * c, nn * c,
                orig={new_id()}), Dx


def _sum_core(x, dim, keepdim, acc, coef=1.0):
    """Reduction over axis d with per-element coefficient a (1 for sum, 1/n for mean), per component key S:
    d in S (coherent): sqrt(P_new) = sum|a_i|sqrt(P_i) (same for sqrt V), W_new = sum|a_i|W_i, key S\\{d};
    else: P_new = min(incidence, n) sum a_i^2 P_i (same for V), W_new = sum|a_i|W_i.
    The global incidence cap survives coordinate projection; only legacy mult[d] is dropped.
    Then the accumulation term with S_hat = sum |a_i|(|v_i| + E_hp,i)."""
    x = _as_shadow(x)
    d = dim % x.ndim
    n = x.shape[d]
    a = abs(coef)
    fn = _drop_axis_fn(d, keepdim)
    v = x.v.sum(d, keepdim=keepdim) * coef
    D = x.D.sum(d, keepdim=keepdim) * a
    comps = {}
    for k, c in x.comps.items():
        if d in k:
            sq = lambda t: (t.sqrt().sum(d, keepdim=keepdim) * a) ** 2
            nc = c.like(sq(c.P), sq(c.Vu), sq(c.Vw), c.W.sum(d, keepdim=keepdim) * a)
        else:
            m = _bi.min(c.incidence, n)
            s2 = lambda t: t.sum(d, keepdim=keepdim) * a * a * m
            nc = c.like(s2(c.P), s2(c.Vu), s2(c.Vw), c.W.sum(d, keepdim=keepdim) * a)
        nc.ctr = _key_drop(c.ctr, fn)
        nc.remap_axes(fn)
        nc.position = ("reduce", c.position, d, keepdim)
        _put(comps, _key_drop(k, fn), nc)
    D = _nan_inf(D)
    if acc is not None:
        S = (x.v.abs() + x.E_hp()).sum(d, keepdim=keepdim)
        # The charge uses the scaled terms (a = 1/n for a mean); the A3 guard uses the unscaled partial sums that a
        # sum-then-scale implementation accumulates, since only those can overflow.
        comp, Dx = _acc_comp(n, S * a, acc, D, phys=S)
        if comp is not None:
            _put(comps, frozenset(), comp)
        D = D + Dx
    return Shadow(v, D, comps, m_int=x.m_int + v.numel() * (n if acc is not None else 1), parents=(x,))


def sum(x, dim, keepdim=False, acc=FP32, out=FP32):
    """sum over dim: v = sum v_i; D = sum D_i; per-component coherent/independent rule; + accumulation term; round."""
    return round_to(_sum_core(x, dim, keepdim, acc), out)


def mean(x, dim, keepdim=False, acc=FP32, out=FP32):
    """mean = sum with coefficients 1/n (v, D, sqrt(P), sqrt(V), W divided by n, i.e. P / n^2); one extra rounding in acc
    if n is not a power of 2; round to out."""
    x = _as_shadow(x)
    n = x.shape[dim % x.ndim]
    s = _sum_core(x, dim, keepdim, acc, coef=1.0 / n)
    if acc is not None and n & (n - 1):
        s = round_to(s, acc)
    return round_to(s, out)


def cumsum(x, dim, acc=FP32, out=FP32):
    """cumsum (Addendum 4 section 7): v_k = sum_{i<=k} v_i, D_k = sum_{i<=k} D_i; per component: d in key ->
    sqrt(P_k) = sum_{i<=k} sqrt(P_i), else P_k = min(incidence, n) sum_{i<=k} P_i;
    W_k = sum_{i<=k} W_i; key becomes key | {d}, preserving the global incidence cap.
    Accumulation: k rounding events conservatively bound prefix k, c_k = u_acc exp(k u_acc)(S_k + k eta_acc), S_k = sum_{i<=k}(|v_i| +
    E_hp,i): one component with key {d}, a fresh id, P = k c_k^2, W = k c_k, D += k eta_acc. Then round to out."""
    x = _as_shadow(x)
    d = dim % x.ndim
    n = x.shape[d]
    cs = lambda t: t.cumsum(d)
    comps = {}
    for k, c in x.comps.items():
        if d in k:
            sq = lambda t: cs(t.sqrt()) ** 2
            nc = c.like(sq(c.P), sq(c.Vu), sq(c.Vw), cs(c.W))
        else:
            m = _bi.min(c.incidence, n)
            nc = c.like(cs(c.P) * m, cs(c.Vu) * m, cs(c.Vw) * m, cs(c.W))
        nc.mult.pop(d, None)
        nc.position = ("cumsum", c.position, d)
        _put(comps, frozenset(k) | {d}, nc)
    D = _nan_inf(cs(x.D))
    if acc is not None:
        ua = fm.get(acc).u
        Sk = cs(x.v.abs() + x.E_hp())
        shp = [1] * x.ndim
        shp[d] = n
        kk = torch.arange(1, n + 1, dtype=F64, device=x.v.device).view(shp)
        comp, Dx = _acc_comp(kk, Sk, acc, D)
        if comp is not None:
            _put(comps, frozenset({d}), comp)
        D = D + Dx
    return round_to(Shadow(cs(x.v), D, comps, m_int=x.m_int + x.numel(), parents=(x,)), out)


def amax(x, dim=None, keepdim=False, absolute=True):
    """amax/max: deterministic: v = max v_i (of |v_i| if absolute); D = max_i E_hp,i; no random part."""
    x = _as_shadow(x)
    val = x.v.abs() if absolute else x.v
    B = x.E_hp()
    if dim is None:
        return Shadow(val.amax(), B.amax(), m_int=x.m_int + 1, parents=(x,), fold=True)
    return Shadow(val.amax(dim, keepdim=keepdim), B.amax(dim, keepdim=keepdim), m_int=x.m_int + x.numel(), parents=(x,), fold=True)


def max(x, dim=None, keepdim=False):
    return amax(x, dim, keepdim, absolute=False)


# ---------------------------------------------------------------------- matmul
def matmul(A, B, acc=FP32, out=FP32, chunk=None, chunk_out=None):
    """matmul(A[..., M, K], B[..., K, N]), Addendum 4 section 2 with keys of Addendum 3. Ordered, A earlier: A's
    components contracted with |vB|, B's with (|vA| + E_hp(A)); D = DA@|vB| + (|vA| + E_hp(A))@DB. B earlier: symmetric.
    Otherwise: A's with |vB|, B's with |vA|, D = DA@|vB| + |vA|@DB + E_hp(A)@E_hp(B). Contraction over K is coherent if
    K is in the key, else uses the global incidence cap min(incidence, K).
    A's result key (S_A \\ {K}) | {N}, B's (S_B \\ {K}) | {M}.
    Accumulation: S_hat = (|vA| + E_hp(A))@(|vB| + E_hp(B)), per-step c = u_acc exp(K u_acc)(S_hat + K eta_acc), K steps, private
    component with a fresh id. Round to out. chunk=c, chunk_out=f: K split in chunks of c, each chunk rounded to f,
    chunks summed in acc."""
    A, B = _align(A, B)
    if chunk is not None:
        return _matmul_chunked(A, B, acc, out, chunk, chunk_out)
    M, K = A.shape[-2:]
    K2, N = B.shape[-2:]
    assert K == K2, (A.shape, B.shape)
    batch = tuple(torch.broadcast_shapes(A.shape[:-2], B.shape[:-2]))
    nb = len(batch)
    sa, sb = batch + (M, K), batch + (K, N)
    vA, vB = A.v.expand(sa), B.v.expand(sb)
    DA, DB = A.D.expand(sa), B.D.expand(sb)
    EA, EB = A.E_hp().expand(sa), B.E_hp().expand(sb)
    v = vA @ vB
    aA, aB = vA.abs(), vB.abs()
    o = _order(A, B)
    if o == "a":
        cA, cB = aB, aA + EA
        D = DA @ aB + (aA + EA) @ DB
    elif o == "b":
        cA, cB = aB + EB, aA
        D = aA @ DB + DA @ (aB + EB)
    else:
        cA, cB = aB, aA
        D = DA @ aB + aA @ DB + EA @ EB
    D = _nan_inf(D)
    comps, deff = {}, {}
    lists = []

    def side(X, is_A):
        xb = X.shape[:-2]
        off = nb - len(xb)
        bax = {i for i in range(nb) if ((1,) * off + tuple(xb))[i] == 1 and batch[i] != 1}
        ax_row, ax_k = (X.ndim - 2, X.ndim - 1) if is_A else (X.ndim - 1, X.ndim - 2)
        out_row, new_ax = (nb, nb + 1) if is_A else (nb + 1, nb)
        shp = sa if is_A else sb
        Cm = cA if is_A else cB
        Vu_tot = torch.zeros(shp, dtype=F64, device=v.device)
        Vw_tot = torch.zeros(shp, dtype=F64, device=v.device)
        res = []
        for k, c in X.comps.items():
            P, Vu, Vw, W = (t.expand(shp) for t in c.fields())
            Vu_tot = Vu_tot + Vu
            Vw_tot = Vw_tot + Vw
            mm = (lambda t: t @ Cm) if is_A else (lambda t: Cm @ t)
            if ax_k in k:
                sq = lambda t: mm(t.sqrt()) ** 2
                nc = c.like(sq(P), sq(Vu), sq(Vw), mm(W))
            else:
                m = _bi.min(c.incidence, K)
                b2 = (lambda t: (t @ (Cm * Cm)) * m) if is_A else (lambda t: ((Cm * Cm) @ t) * m)
                nc = c.like(b2(P), b2(Vu), b2(Vw), mm(W))
            amap = lambda a: (a + off if a < X.ndim - 2 else (out_row if a == ax_row else None))
            nk = frozenset(_key_drop(k, amap) | bax | {new_ax})
            nc.ctr = frozenset(_key_drop(c.ctr, amap) | {new_ax})
            nc.remap_axes(amap)
            nc.position = ("matmul", c.position, is_A, tuple(shp), tuple(v.shape))
            res.append((nk, nc))
        lists.append(res)
        if X.comps:
            deff[new_ax] = dict(side="A" if is_A else "B", Vu=Vu_tot, Vw=Vw_tot, other=vB if is_A else vA)

    side(A, True)
    side(B, False)
    for res in lists:
        for nk, nc in res:
            _put(comps, nk, nc)
    Shat = (aA + EA) @ (aB + EB)
    comp, Dx = _acc_comp(K, Shat, acc, D)
    if comp is not None:
        _put(comps, frozenset(), comp)
    D = D + Dx
    return round_to(Shadow(v, D, comps, None, None, deff, _mint(A, B) + K * v.numel(), parents=(A, B), fold=o is None), out)


bmm = matmul


def _matmul_chunked(A, B, acc, out, c, chunk_out):
    K = A.shape[-1]
    nc = -(-K // c)
    if nc * c != K:
        A = pad_last(A, nc * c - K)
        B = transpose(pad_last(transpose(B, -1, -2), nc * c - K), -1, -2)
    Ar = reshape(A, A.shape[:-1] + (nc, c))                       # [..., M, nc, c]
    Ar = transpose(Ar, -2, -3)                                   # [..., nc, M, c]
    Br = reshape(B, B.shape[:-2] + (nc, c, B.shape[-1]))          # [..., nc, c, N]
    part = matmul(Ar, Br, acc=acc, out=chunk_out)                 # [..., nc, M, N]
    return sum(part, -3, acc=acc, out=out)


def einsum(eq, a, b, acc=FP32, out=FP32):
    """2-operand contraction einsum (e.g. 'bhid,bhjd->bhij'), mapped onto batched matmul."""
    lhs, rhs = eq.replace(" ", "").split("->")
    ia, ib = lhs.split(",")
    batch = [c for c in rhs if c in ia and c in ib]
    m = [c for c in rhs if c in ia and c not in ib]
    n = [c for c in rhs if c in ib and c not in ia]
    k = [c for c in ia if c in ib and c not in rhs]
    A = permute(a, [ia.index(c) for c in batch + m + k])
    B = permute(b, [ib.index(c) for c in batch + k + n])
    bs = A.shape[:len(batch)]
    Ms, Ks = A.shape[len(batch):len(batch) + len(m)], A.shape[len(batch) + len(m):]
    Ns = B.shape[len(batch) + len(k):]
    A = reshape(A, bs + (math.prod(Ms), math.prod(Ks)))
    B = reshape(B, bs + (math.prod(Ks), math.prod(Ns)))
    C = matmul(A, B, acc=acc, out=out)
    C = reshape(C, bs + tuple(Ms) + tuple(Ns))
    order = batch + m + n
    return permute(C, [order.index(c) for c in rhs])


# ---------------------------------------------------------------------- softmax
def softmax(x, dim=-1, acc=FP32, out=FP32, mask=None):
    """softmax composed from the rules: m = shift_max(x) (exact for exact x, else the max rule), e = exp(x - m),
    s = sum(e), p = div(e, s). mask=True entries are excluded (p = 0 there)."""
    e, s = _softmax_parts(x, dim, acc, mask)
    return div(e, s, out=out)


def shift_max(x, dim, mask=None):
    """The max subtracted before exp (softmax, logsumexp). If x is exact, the kernel's max is the exact max and the
    shift is error-free. Otherwise the kernel subtracts the max of its own perturbed values, which the calculus does
    not know to cancel (audit F6), so the shift is modelled by the max rule: |max x^ - max x| <= max E_hp, in D."""
    x = _as_shadow(x)
    d = dim % x.ndim
    if not bool((x.E_hp() > 0).any()):
        vm = x.v if mask is None else x.v.masked_fill(mask, -math.inf)
        return Shadow(vm.amax(d, keepdim=True), fixed_inputs=x.fixed_inputs)
    xm = x if mask is None else where(mask, const(-math.inf, like=x), x)
    return max(xm, d, keepdim=True)


def _softmax_parts(x, dim, acc, mask):
    x = _as_shadow(x)
    d = dim % x.ndim
    mask = None if mask is None else mask.to(x.v.device)
    m = shift_max(x, d, mask)
    xs = x if mask is None else where(mask, m, x)
    e = exp(sub(xs, m, out=acc), out=acc)
    if mask is not None:
        e = masked_fill(e, mask, 0.0)
    s = sum(e, d, keepdim=True, acc=acc, out=acc)
    return e, s


def softmax_flash(x, dim=-1, acc=FP32, p_fmt="bf16", mask=None):
    """FlashAttention numerics (attn_emul in oracle.py): unnormalized e = exp(x - m) rounded to p_fmt before the PV
    matmul, l = sum(e) kept in acc; returns (e_rounded, l). Normalize after PV: div(matmul(e_rounded, V), l)."""
    e, s = _softmax_parts(x, dim, acc, mask)
    return cast(e, p_fmt), s


# ---------------------------------------------------------------------- shape ops
def _shape_op(x, fn, keymap, axmap=None, stamp=(), mult_scale=None, *, position=None, incidence_scale=None):
    """Apply fn to v, D and every component field; remap keys (and contraction marks) with keymap and per-axis
    attributes (mult, ptag) with axmap; stamp fresh perm tags on the axes in `stamp`; multiply mult by mult_scale.
    Every view updates the WHOLE position map, even when the changed axis is later dropped. A fresh token is the
    conservative default; a deterministic descriptor may be supplied when equal descriptors certify equal maps.
    incidence_scale(key) covers non-injective maps or maps that vary along shared axes."""
    if position is None:
        position = new_tag()
    comps = {}
    for k, c in x.comps.items():
        nc = c.map(fn)
        nc.position = ("view", c.position, position)
        if incidence_scale is not None:
            nc.incidence *= incidence_scale(k)
        nc.ctr = keymap(c.ctr)
        if axmap is not None:
            nc.remap_axes(axmap)
        for d in stamp:
            nc.ptag[d] = new_tag()
        for d, s in (mult_scale or {}).items():
            nc.mult[d] = nc.mult.get(d, 1) * s
        _put(comps, keymap(k), nc)
    out = Shadow(fn(x.v), fn(x.D), comps, x.fmt, m_int=x.m_int, parents=(x,))
    if x.flipq is not None:
        out.flipq = fn(x.flipq)
    if x.pre is not None:
        out.pre = _shape_op(x.pre, fn, keymap, axmap, stamp, mult_scale,
                            position=position, incidence_scale=incidence_scale)
    return out


def _reshape_groups(old, new):
    groups, i, j = [], 0, 0
    while i < len(old) or j < len(new):
        oa, na, po, pn = [], [], 1, 1
        if i < len(old):
            oa.append(i); po *= old[i]; i += 1
        if j < len(new):
            na.append(j); pn *= new[j]; j += 1
        while po != pn:
            if po < pn and i < len(old):
                oa.append(i); po *= old[i]; i += 1
            elif j < len(new):
                na.append(j); pn *= new[j]; j += 1
            else:
                raise ValueError(f"cannot reshape {old} -> {new}")
        groups.append((oa, na))
    return groups


def reshape(x, shape):
    """reshape/view: keys follow the axes; merging axes merges keys, splitting a shared axis shares all its parts.
    mult of a new axis = product of the mults of its old axes; a moved old axis gives the new axes a fresh tag."""
    shape = tuple(shape)
    if -1 in shape:
        known = math.prod(s for s in shape if s != -1)
        shape = tuple(x.numel() // known if s == -1 else s for s in shape)
    groups = _reshape_groups(x.shape, shape)

    def km(key):
        out = set()
        for oa, na in groups:
            if key & set(oa):
                out |= set(na)
        return frozenset(out)

    comps = {}
    for k, c in x.comps.items():
        nc = c.map(lambda t: t.reshape(shape))
        if x.shape != shape:
            nc.position = ("reshape", c.position, x.shape, shape)
        # A group containing an old shared axis becomes wholly shared. Otherwise
        # reshape is bijective on that group's unshared coordinates, so M is unchanged.
        nc.ctr = km(c.ctr)
        mult, ptag = {}, {}
        for oa, na in groups:
            m = math.prod(c.mult.get(o, 1) for o in oa)
            tagged = any(o in c.ptag for o in oa)
            for n_ in na:
                if m > 1:
                    mult[n_] = m
                if tagged:
                    ptag[n_] = new_tag()
        nc.mult, nc.ptag = mult, ptag
        _put(comps, km(k), nc)
    out = Shadow(x.v.reshape(shape), x.D.reshape(shape), comps, x.fmt, m_int=x.m_int, parents=(x,))
    if x.flipq is not None:
        out.flipq = x.flipq.reshape(shape)
    if x.pre is not None:
        out.pre = reshape(x.pre, shape)
    return out


def permute(x, dims):
    """permute: keys and per-axis attributes are remapped with the permutation."""
    dims = [d % x.ndim for d in dims]
    inv = {d: i for i, d in enumerate(dims)}
    return _shape_op(x, lambda t: t.permute(*dims), lambda k: frozenset(inv[a] for a in k), lambda a: inv[a],
                     position=("permute", tuple(dims)))


def transpose(x, d0, d1):
    dims = list(range(x.ndim))
    d0, d1 = d0 % x.ndim, d1 % x.ndim
    dims[d0], dims[d1] = dims[d1], dims[d0]
    return permute(x, dims)


def unsqueeze(x, d):
    d = d % (x.ndim + 1)
    return reshape(x, x.shape[:d] + (1,) + x.shape[d:])


def getitem(x, idx):
    """index/slice (basic indexing: ints, slices, None, Ellipsis); slicing never duplicates elements."""
    if not isinstance(idx, tuple):
        idx = (idx,)
    nreal = len([t for t in idx if t is not None and t is not Ellipsis])
    if any(t is Ellipsis for t in idx):
        p = [i for i, t in enumerate(idx) if t is Ellipsis][0]
        idx = idx[:p] + (slice(None),) * (x.ndim - nreal) + idx[p + 1:]
    else:
        idx = idx + (slice(None),) * (x.ndim - nreal)
    m, old, new, moved, coords = {}, 0, 0, {}, []
    for t in idx:
        if t is None:
            coords.append(None)
            new += 1
        elif isinstance(t, int):
            coords.append(("int", t % x.shape[old]))
            old += 1
        elif isinstance(t, slice):
            start, stop, step = t.indices(x.shape[old])
            coords.append(("slice", start, stop, step))
            if (start, step) != (0, 1):
                moved[new] = (start, step)
            m[old] = new; old += 1; new += 1
        else:
            raise TypeError("advanced indexing: use gather/index_select")
    out = _shape_op(x, lambda t: t[idx], lambda k: frozenset(m[a] for a in k if a in m), lambda a: m.get(a),
                    position=("index", x.shape, tuple(coords)))
    # A slice with a nonzero start or a step moves elements along its axis (output i holds input start + i*step).
    # Two views with different offsets must not look like the same position map (audit F1), so the tag records the
    # offset deterministically: views with equal offsets keep equal tags.
    node = out
    while node is not None and moved:
        for c in node.comps.values():
            for d, off in moved.items():
                c.ptag[d] = ("slice", c.ptag.get(d), off)
        node = node.pre
    return out


def _is_identity(index, d):
    n = index.shape[d]
    shp = [1] * index.ndim
    shp[d] = n
    return bool((index == torch.arange(n, device=index.device).view(shp)).all())


def gather(x, dim, index):
    """gather by index. Values pass through unchanged; a repeated index along dim reuses one element's error, so dim
    joins every key (Addendum 3 broadcasting rule); a permuting gather stamps a fresh perm tag on dim."""
    d = dim % x.ndim
    s = index.sort(d).values
    n = index.shape[d]
    dup = n > 1 and bool((s.narrow(d, 1, n - 1) == s.narrow(d, 0, n - 1)).any())
    km = (lambda k: frozenset(k) | {d}) if dup else (lambda k: frozenset(k))
    stamp = () if (index.shape[d] == x.shape[d] and _is_identity(index, d)) else (d,)
    # A row-dependent gather may send one event to different columns on different
    # shared rows, even if each row's indices are unique. Its unshared support can
    # grow by at most the output length along d. If d becomes shared it is quotiented
    # out; with no shared axes and unique indices, gather is injective on support.
    scale = lambda k: n if stamp and k and d not in km(k) else 1
    return _shape_op(x, lambda t: torch.gather(t, d, index.expand(index.shape)), km, lambda a: a, stamp,
                     incidence_scale=scale)


def index_select(x, dim, index):
    """index_select; repeated indices make dim a shared axis (as gather); a permutation stamps a perm tag."""
    d = dim % x.ndim
    dup = index.unique().numel() < index.numel()
    km = (lambda k: frozenset(k) | {d}) if dup else (lambda k: frozenset(k))
    ident = index.numel() == x.shape[d] and bool((index == torch.arange(x.shape[d], device=index.device)).all())
    return _shape_op(x, lambda t: t.index_select(d, index), km, lambda a: a, () if ident else (d,))


def roll(x, shifts, dim):
    """roll moves elements along dim: fresh perm tag."""
    d = dim % x.ndim
    return _shape_op(x, lambda t: t.roll(shifts, d), lambda k: frozenset(k), lambda a: a, (d,))


def flip(x, dim):
    """flip moves elements along dim: fresh perm tag."""
    d = dim % x.ndim
    return _shape_op(x, lambda t: t.flip(d), lambda k: frozenset(k), lambda a: a, (d,))


def repeat(x, k, dim):
    """tile x k times along dim: mult[dim] *= k."""
    d = dim % x.ndim
    reps = [1] * x.ndim
    reps[d] = k
    return _shape_op(x, lambda t: t.repeat(*reps), lambda kk: frozenset(kk), lambda a: a, (), {d: k},
                     position=("repeat", d, k), incidence_scale=lambda key: k if d not in key else 1)


def cat(xs, dim):
    """cat: v, D and components concatenated (keys = union, missing components are 0). Operands with overlapping orig
    may hold the same random variable at several positions along dim: mult[dim] = sum of their mults; cat stamps a
    fresh perm tag on dim."""
    xs = _align(*xs)
    d = dim % xs[0].ndim
    keys = set()
    for x in xs:
        keys |= set(x.comps)
    comps = {}
    tag = new_tag()
    for k in keys:
        parts, present = [], []
        for x in xs:
            c = x.comps.get(k)
            if c is None:
                z = torch.zeros_like(x.v)
                parts.append((z, z, z, z))
            else:
                parts.append(c.fields())
                present.append(c)
        orig = frozenset().union(*[c.orig for c in present])
        overlap = any(present[i].orig & present[j].orig for i in range(len(present)) for j in range(i + 1, len(present)))
        mult = {}
        for c in present:
            for a, m in c.mult.items():
                mult[a] = _bi.max(mult.get(a, 1), m)
        if overlap:
            mult[d] = _bi.sum(c.mult.get(d, 1) for c in present)
        ptag = dict(present[0].ptag)
        for c in present[1:]:
            # Per-axis metadata is retained for compatibility; the global cap and
            # whole position token below carry the compositional guarantee.
            for a in set(ptag) | set(c.ptag):
                if ptag.get(a) != c.ptag.get(a):
                    ptag[a] = new_tag()
        ptag[d] = tag
        ctr = frozenset(k)
        for c in present:
            ctr &= c.ctr
        # Even equal input maps occupy different output coordinates under cat.
        incidence = (_bi.sum(c.incidence for c in present) if overlap
                     else _bi.max(c.incidence for c in present))
        nc = Comp(*[torch.cat([p[i] for p in parts], d) for i in range(4)], ctr=ctr, orig=orig,
                  mult=mult, ptag=ptag, incidence=incidence)
        _put(comps, k, nc)
    fmts = {x.fmt for x in xs}
    out = Shadow(torch.cat([x.v for x in xs], d), torch.cat([x.D for x in xs], d), comps,
                 fmts.pop() if len(fmts) == 1 else None, m_int=_mint(*xs), parents=xs)
    if all(x.pre is not None for x in xs):
        out.pre = cat([x.pre for x in xs], d)
    return out


def stack(xs, dim):
    return cat([unsqueeze(_as_shadow(x), dim) for x in xs], dim)


def split(x, size, dim):
    d = dim % x.ndim
    n = x.shape[d]
    out, i = [], 0
    while i < n:
        sl = [slice(None)] * x.ndim
        sl[d] = slice(i, _bi.min(n, i + size))
        out.append(getitem(x, tuple(sl)))
        i += size
    return out


def pad_last(x, n):
    """Append n exact zeros along the last axis."""
    z = Shadow(torch.zeros(x.shape[:-1] + (n,), dtype=F64, device=x.v.device), fixed_inputs=x.fixed_inputs)
    return cat([x, z], -1)
