"""vLLM Mamba2 SSD subject (Task 2b): mamba_chunk_scan_combined at the post-fix merge of PR #21783 (correct kernel) and
at its pre-fix base (a real bug: the dA_cs boundary of a pseudo chunk is loaded at pid_m * BLOCK_SIZE_M + c_off - 1
instead of c_off - 1 in _chunk_scan_fwd_kernel, so rows past the first BLOCK_SIZE_M rows of a sequence that starts
inside a chunk get a wrong decay of the initial state).

Ops
  ssd         batched, no initial states, return_final_states=True        -> outputs y (input dtype), final (fp32)
  ssd_varlen  continuous batching (batch 1, packed sequences, seq_idx, chunk_indices/offsets, initial states),
              return_varlen_states=True                                   -> outputs y, states (input dtype)
  Layouts of ssd_varlen follow one rule: a sequence that starts inside a chunk ends inside (or at the end of) that chunk.
  The post-fix kernel is exact for these. When such a sequence continues into the next chunk, the post-fix kernel is still
  wrong (_state_passing_fwd_kernel decays the sequence's initial state over the whole chunk instead of from the
  sequence start): those layouts form the "probe" phase, reported separately.

Inputs follow the commit's test (generate_random_inputs): A = -exp(U(0,1)), dt = softplus(N(0,1) - 4), B, C ~ N(0,1),
x ~ the data kind of the seed (gauss / t3 / outlier), initial states 0.5 N(0,1) in fp32; dt_softplus=False, D=None.

numoracle reference: the kernels' dataflow, step by step (see ref_ssd). Precision of every step follows the code:
fp32 elementwise math, tl.exp = triton_fast profile, tl.cumsum in fp32, tl.dot with fp32 accumulation in acc_mode
("rz", 16) (Step 0 calibration), tl.dot operands: values cast to the input dtype by the kernel (B * scale, cb * decay,
states) are rounded there; fp32 operands are rounded to tf32 (Triton's default input_precision); the state-passing output
and the varlen states are stored in the input dtype (out_dtype=C.dtype); y is stored in the input dtype.
"""
import ast
import math
import os
import re

import torch
import triton
import triton.language as tl

import numoracle.formats as fm
import numoracle.shadow as no
from experiments import vllm_loader as VL
from experiments.liger_subjects import DTYPES, KINDS, gen
from experiments.mutations import Mutant

PR23279_SHA = "e041314184e3b1c4d797b2b025a5a9f54ade5a00"   # upstream fix of the residual state-passing bug
F64 = torch.float64
FAST = "triton_fast"
ACC_MODE = ("rz", 16)
# The calibrated accumulator mode of this GPU (Step 0) overrides the default; colab_run passes it through this variable.
if os.environ.get("NUMORACLE_ACC_MODE"):
    import json as _json
    _m = _json.loads(os.environ["NUMORACLE_ACC_MODE"])
    ACC_MODE = tuple(_m) if isinstance(_m, list) else _m
# ssd:        (batch, seqlen, nheads, headdim, ngroups, dstate, chunk_size)
# ssd_varlen: (chunk_size, nheads, headdim, ngroups, dstate, sequence lengths)
SHAPES = {
    "ssd": [(1, 256, 8, 64, 1, 64, 128), (2, 200, 6, 40, 2, 32, 64), (1, 512, 4, 32, 1, 128, 256),
            (2, 96, 40, 24, 1, 16, 32)],
    "ssd_varlen": [(128, 4, 32, 1, 32, (150, 106)), (256, 3, 24, 1, 16, (37, 219, 256)),
                   (128, 4, 64, 2, 64, (64, 30, 34, 128)), (64, 80, 16, 4, 32, (64, 100, 28))],
}
# probe layouts: a sequence starts inside a chunk and continues into the next one (the residual bug of the post-fix
# commit); the closer to the chunk end it starts, the larger the error (250 + 134 at chunk 128: y off by up to 60%)
PROBE_SHAPES = {"ssd_varlen": [(128, 4, 32, 1, 32, (250, 134)), (256, 3, 24, 1, 16, (100, 412)),
                               (64, 8, 16, 2, 32, (60, 68))]}
FILES = {"bmm": "ssd_bmm", "state": "ssd_chunk_state", "pass": "ssd_state_passing", "scan": "ssd_chunk_scan"}
MUT_CFG = {
    "bmm": dict(kernels=["_bmm_chunk_fwd_kernel"], in_ptr="a_ptr"),
    "state": dict(kernels=["_chunk_cumsum_fwd_kernel", "_chunk_state_fwd_kernel", "_chunk_state_varlen_kernel"],
                  in_ptr={"_chunk_cumsum_fwd_kernel": "dt_ptr", "_chunk_state_fwd_kernel": "x_ptr",
                          "_chunk_state_varlen_kernel": "x_ptr"}),
    "pass": dict(kernels=["_state_passing_fwd_kernel"], in_ptr="out_ptr"),
    "scan": dict(kernels=["_chunk_scan_fwd_kernel"], in_ptr="x_ptr"),
}
COMMON_CFG = dict(launch=[], limit_names={"chunk_size_limit", "hdim", "dstate", "nheads", "dim", "chunk_size", "seqlen"},
                  scale_names={"scale", "scale_m", "dt_k"},
                  disabled_body=re.compile(r"^HAS_DT_BIAS$|^DT_SOFTPLUS$|^HAS_D$|^HAS_Z$|^D_HAS_HDIM$"),
                  disabled_else=re.compile(r"^BLOCK_SIZE_DSTATE <= 128$"),
                  # integer quantities are not rounding targets
                  skip_target=r"chunk_size_limit|K_MAX|^c_|seq_idx|num_pid|^offs|start|end",
                  # fp32 storage (dt_out, dA_cumsum, fp32 chunk states, CB, final states, initial states): an upcast after
                  # loading it or a truncating store into it is a no-op by construction
                  fp32_ptrs={"_chunk_cumsum_fwd_kernel": r"dt_out|dA_cs",
                             "_chunk_state_fwd_kernel": r"states_ptr|dt_ptr|dA_cumsum",
                             "_chunk_state_varlen_kernel": r"dt_ptr|dA_cumsum|initstates",
                             "_state_passing_fwd_kernel": r"^states_ptr|final_states|dA_cs|initstates",
                             "_bmm_chunk_fwd_kernel": r"out_ptr",
                             "_chunk_scan_fwd_kernel": r"cb_ptr|dt_ptr|dA_cumsum|initstates"},
                  m3_loop_cast=True,
                  # commuting integer index arithmetic is not a numerical equivalent
                  equiv_skip=r"BLOCK_SIZE|chunk_size|offs_|hdim|dstate|\bk\b|\(c \+ 1\)")
ALT_PINS = {   # E-config equivalents: another entry of the kernel's own autotune list
    "_chunk_scan_fwd_kernel": {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
    "_bmm_chunk_fwd_kernel": {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
    "_chunk_state_fwd_kernel": {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
    "_chunk_state_varlen_kernel": {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
    "_chunk_cumsum_fwd_kernel": {"BLOCK_SIZE_H": 1},
    "_state_passing_fwd_kernel": {"BLOCK_SIZE": 128},
}


def shape_label(op, shape):
    if op == "ssd":
        return "b{}xL{}xh{}xp{}xg{}xn{}xc{}".format(*shape)
    cs, H, P, G, N, lens = shape
    return f"c{cs}xh{H}xp{P}xg{G}xn{N}xL" + "+".join(map(str, lens))


# ---------------------------------------------------------------------------- inputs, kernel call, torch reference
def make_inputs(op, shape, dt, seed, kind, device, ci_fn):
    t = DTYPES[dt]
    g = torch.Generator().manual_seed(seed * 7919 + 13)
    if op == "ssd":
        Bt, L, H, P, G, N, cs = shape
        lens = None
    else:
        cs, H, P, G, N, lens = shape
        Bt, L = 1, sum(lens)
    A = (-torch.exp(torch.rand(H, generator=g))).to(t)
    dtv = torch.nn.functional.softplus(torch.randn(Bt, L, H, generator=g) - 4).to(t)
    X = gen(kind, (Bt, L, H, P), seed * 7919 + 1, "cpu").to(t)
    Bm = torch.randn(Bt, L, G, N, generator=g).to(t)
    Cm = torch.randn(Bt, L, G, N, generator=g).to(t)
    d = dict(op=op, A=A, dt=dtv, X=X, B=Bm, C=Cm, cs=cs, G=G, lens=lens)
    if lens is not None:
        # initial states in the input dtype, as vLLM passes them: the SSM state cache has the model dtype
        # (gpu_model_runner kv_cache_dtype = model dtype for cache_dtype "auto") and its cont-batch test feeds back the
        # previous varlen states (C's dtype). fp32 initial states with bf16/fp16 C do not compile in _chunk_scan_fwd_kernel
        # (prev_states_ptr would switch between pointer<bf16> and pointer<fp32>).
        d["init"] = (0.5 * torch.randn(len(lens), H, P, N, generator=g)).to(t)
        cu = torch.tensor((0,) + tuple(lens)).cumsum(0)
        seq_idx = torch.zeros(1, L, dtype=torch.int32)
        for i in range(len(lens)):
            seq_idx[0, cu[i]:cu[i + 1]] = i
        ci, co = ci_fn(cu, cs, int(cu[-1]))
        d.update(cu=cu, seq_idx=seq_idx, chunk_indices=ci, chunk_offsets=co)
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in d.items()}


def run_kernel(mod, op, inp):
    Y = torch.empty_like(inp["X"])
    if op == "ssd":
        fin = mod.mamba_chunk_scan_combined(inp["X"], inp["dt"], inp["A"], inp["B"], inp["C"], inp["cs"], D=None,
                                            return_final_states=True, out=Y)
        return dict(y=Y, final=fin)
    st = mod.mamba_chunk_scan_combined(inp["X"], inp["dt"], inp["A"], inp["B"], inp["C"], inp["cs"], D=None,
                                       cu_seqlens=inp["cu"], seq_idx=inp["seq_idx"], chunk_indices=inp["chunk_indices"],
                                       chunk_offsets=inp["chunk_offsets"], return_varlen_states=True,
                                       initial_states=inp["init"], out=Y)
    return dict(y=Y, states=st)


def _heads(T, H):
    """(…, G, N) -> (…, H, N): head h uses group h // (H / G) (as the kernels do)."""
    G = T.shape[-2]
    return T.repeat_interleave(H // G, dim=-2)


def torch_ref(ssd_min, op, inp):
    """The commit's ssd_minimal_discrete in the input dtype (what its test compares against)."""
    X, dt, A, B, C, cs = inp["X"], inp["dt"], inp["A"], inp["B"], inp["C"], inp["cs"]
    H = X.shape[2]
    Bh, Ch = _heads(B, H), _heads(C, H)
    if op == "ssd":
        L = X.shape[1]
        bl = cs if L % cs == 0 else L
        Y, fin = ssd_min(X * dt.unsqueeze(-1), A * dt, Bh, Ch, bl)
        return dict(y=Y, final=fin)
    ys, sts = [], []
    cu = inp["cu"].tolist()
    for j in range(len(cu) - 1):
        s, e = cu[j], cu[j + 1]
        init = inp["init"][j].to(X.dtype)[None, None]
        Y, fin = ssd_min(X[:, s:e] * dt[:, s:e].unsqueeze(-1), A * dt[:, s:e], Bh[:, s:e], Ch[:, s:e], e - s,
                         initial_states=init)
        ys.append(Y)
        sts.append(fin[0])
    return dict(y=torch.cat(ys, 1), states=torch.stack(sts))


# ---------------------------------------------------------------------------- numoracle reference
# How tl.dot treats fp32 operands (default input_precision "tf32"), measured on the device by calibrate_tf32():
# "rn" = rounded to tf32 to nearest, "rz" = truncated to tf32 (tensor cores ignoring the 13 low mantissa bits),
# "ieee" = not rounded (CPU interpreter). Set by VllmSSD.__init__.
TF32 = {"mode": "rn"}


def _tf32_bits(x, mode):
    """Emulate the tf32 conversion of fp32 tensor x (calibration only)."""
    b = x.contiguous().view(torch.int32)
    if mode == "rn":
        b = b + 0x0FFF + ((b >> 13) & 1)
    elif mode == "ieee":
        return x
    return (b & -8192).view(torch.float32)


@triton.jit
def _tf32_probe_kernel(a_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    om = tl.arange(0, M)
    on = tl.arange(0, N)
    ok = tl.arange(0, K)
    a = tl.load(a_ptr + om[:, None] * K + ok[None, :])
    b = tl.load(b_ptr + ok[:, None] * N + on[None, :])
    tl.store(c_ptr + om[:, None] * N + on[None, :], tl.dot(a, b))


def calibrate_tf32(device):
    """Which tf32 operand conversion does tl.dot use on this device? One 64x16 @ 16x64 fp32 tl.dot (K = 16: a single
    accumulation block, so accumulation error ~1e-7 relative, far below the ~5e-4 operand effect) against float64
    products of the operands converted three ways; the closest wins. Returns dict(mode, dev)."""
    if device != "cuda" or not torch.cuda.is_available():
        return dict(mode="rn", dev={}, how="not calibrated (CPU interpreter: fp32 dots are exact; round-to-nearest tf32 "
                                          "is a conservative model)")
    g = torch.Generator().manual_seed(0)
    a = torch.randn(64, 16, generator=g)
    b = torch.randn(16, 64, generator=g)
    c = torch.empty(64, 64, device="cuda")
    _tf32_probe_kernel[(1,)](a.cuda(), b.cuda(), c, 64, 64, 16)
    c = c.double().cpu()
    dev = {m: float((c - _tf32_bits(a, m).double() @ _tf32_bits(b, m).double()).abs().max()) for m in ("ieee", "rn", "rz")}
    mode = min(dev, key=dev.get)
    return dict(mode=mode, dev=dev, how="calibrated on this GPU (max |tl.dot - float64 of converted operands|: " +
                ", ".join(f"{m} {v:.2e}" for m, v in dev.items()) + ")")


def _tf32_trunc(s):
    """Truncating tf32 conversion of an fp32 operand: |RZ(z) - z| <= ulp(z) <= 2 u_tf32 |z| (+ 2 eta below the normal
    range), deterministic and one-signed, so it enters D like the rz accumulation rule (Addendum 4 section 5):
    D += 2 u (|v| + E_hp) + 2 eta, no random component."""
    f = fm.get("tf32")
    A = s.v.abs() + s.E_hp()
    return no.Shadow(s.v, s.D + 2 * f.u * A + 2 * f.eta, dict(s.comps), f, None, s.deff, s.m_int + s.numel())


def _op(s, dt, exact=False):
    """Operand of tl.dot: fp32 operands get the device's tf32 conversion (TF32["mode"]); otherwise the kernel's cast to
    the input dtype (a value that already is an input-dtype number, exact=True, is not rounded again)."""
    if dt == "fp32":
        mode = TF32["mode"]
        return no.cast(s, "tf32") if mode == "rn" else _tf32_trunc(s) if mode == "rz" else s
    return s if exact else no.cast(s, dt)


def _store(s, dt):
    """Store in the input dtype (no rounding for fp32: the fp32 value is what is stored)."""
    return s if dt == "fp32" else no.cast(s, dt)


def _dot(a, b):
    """tl.dot: fp32 accumulation in the Step 0 accumulation mode; the fp32 result is not rounded further."""
    with no.options(acc_mode=ACC_MODE):
        return no.matmul(a, b, acc="fp32", out=None)


def _stack0(xs):
    """Stack independent results along a new leading axis (basic indexing: the new axis is not a shared axis)."""
    return no.cat([no.getitem(x, (None,)) for x in xs], 0)


def _zeros(shape, device):
    return no.Shadow(torch.zeros(shape, dtype=F64, device=device))


def _stream(x, dtv, A, Bg, Cg, cs, dt, seqs, init, has_init, varlen):
    """One stream (batch element) of the SSD: x (L, H, P), dtv (L, H), A (H,), Bg / Cg (L, G, N) as torch tensors in the
    input dtype; seqs = [(start, end)]; init (S, H, P, N) fp32 or None. Returns numoracle shadows y (L, H, P) and the
    per-sequence final states (S, H, P, N) (fp32 chain; the caller decides the stored dtype)."""
    dev = x.device
    L, H, P = x.shape
    G, N = Bg.shape[-2:]
    nc = -(-L // cs)
    pad = nc * cs - L
    padL = lambda t: torch.cat([t, torch.zeros((pad,) + tuple(t.shape[1:]), dtype=t.dtype, device=dev)]) if pad else t
    x, dtv, Bg, Cg = (padL(t) for t in (x, dtv, Bg, Cg))
    rep = H // G
    hidx = torch.arange(H, device=dev) // rep
    seq = torch.full((nc * cs,), -1, dtype=torch.long, device=dev)
    for j, (s, e) in enumerate(seqs):
        seq[s:e] = j
    seq_c = seq.view(nc, cs)
    sx = no.reshape(no.shadow(x), (nc, cs, H, P))
    sdt = no.reshape(no.shadow(dtv), (nc, cs, H))
    sB = no.reshape(no.shadow(Bg), (nc, cs, G, N))
    sC = no.reshape(no.shadow(Cg), (nc, cs, G, N))
    sA = no.shadow(A)
    # 1. _chunk_cumsum_fwd_kernel: dA = dt * A (fp32), dA_cs = tl.cumsum over the chunk (fp32)
    dA = no.mul(sdt, sA, "fp32")
    dA_cs = no.cumsum(dA, 1, acc="fp32", out=None)                             # (nc, cs, H)
    # 2. _chunk_state_fwd_kernel: states[c] = x^T . cast(B * exp(dA_last - dA_cs_k) * dt_k), fp32 accumulation
    dA_last = no.getitem(dA_cs, (slice(None), slice(cs - 1, cs), slice(None)))      # (nc, 1, H)
    sc = no.mul(no.exp(no.sub(dA_last, dA_cs, "fp32"), "fp32", lib=FAST), sdt, "fp32")
    if varlen:
        last = torch.stack([seq_c[c][seq_c[c] >= 0][-1] if bool((seq_c[c] >= 0).any()) else torch.tensor(-1, device=dev)
                            for c in range(nc)])
        m_last = (seq_c == last[:, None])[:, :, None].expand(nc, cs, H)
        sc = no.where(m_last, sc, no.const(0.0))
    sBh = no.index_select(sB, 2, hidx)                                         # (nc, cs, H, N)
    sCh = no.index_select(sC, 2, hidx)
    bs = no.mul(sBh, no.getitem(sc, (Ellipsis, None)), "fp32")
    new = _dot(no.permute(_op(sx, dt, exact=True), (0, 2, 3, 1)), no.permute(_op(bs, dt), (0, 2, 1, 3)))  # (nc, H, P, N)
    # 3. state chain per sequence (fp32): S_j(c) = state entering chunk c of sequence j
    states_in = {}                                                             # (j, c) -> shadow (H, P, N)
    for j, (s, e) in enumerate(seqs):
        c0, c1 = s // cs, (e - 1) // cs
        if has_init:
            cur = no.shadow(init[j])
        else:
            cur = _zeros((H, P, N), dev)
        states_in[(j, c0)] = cur
        for c in range(c0, c1 + (0 if varlen else 1)):          # batched: also the final state (after the last chunk)
            dl = no.getitem(dA_last, (c, 0, slice(None)))                         # (H,)
            off = s - c * cs
            if c == c0 and off > 0:                                              # decay from the sequence start
                bnd = no.getitem(dA_cs, (c, off - 1, slice(None)))
                dl = no.sub(dl, bnd, "fp32")
            scale = no.reshape(no.exp(dl, "fp32", lib=FAST), (H, 1, 1))
            cur = no.add(no.mul(scale, cur, "fp32"), no.getitem(new, (c,)), "fp32")
            states_in[(j, c + 1)] = cur
    # 4. _bmm_chunk_fwd_kernel: CB[c][g] = C . B^T (fp32 accumulation, fp32 output), zero across sequences
    CB = _dot(no.permute(_op(sC, dt, exact=True), (0, 2, 1, 3)), no.permute(_op(sB, dt, exact=True), (0, 2, 3, 1)))
    # (nc, G, cs, cs)
    same = seq_c[:, :, None] == seq_c[:, None, :]                              # (nc, cs, cs)
    if varlen:
        CB = no.where(same[:, None], CB, no.const(0.0))
    CBh = no.index_select(CB, 1, hidx)                                         # (nc, H, cs, cs)
    # 5. _chunk_scan_fwd_kernel
    dAh = no.permute(dA_cs, (0, 2, 1))                                         # (nc, H, cs)
    dth = no.permute(sdt, (0, 2, 1))
    decay = no.exp(no.sub(no.getitem(dAh, (Ellipsis, None)), no.getitem(dAh, (Ellipsis, None, slice(None))), "fp32"),
                   "fp32", lib=FAST)                                           # (nc, H, cs, cs)
    cbk = no.mul(no.mul(CBh, decay, "fp32"), no.getitem(dth, (slice(None), slice(None), None, slice(None))), "fp32")
    causal = torch.ones(cs, cs, dtype=torch.bool, device=dev).tril()
    keep = (causal[None] & same)[:, None].expand(nc, H, cs, cs)
    cbk = no.where(keep, cbk, no.const(0.0))
    xh = no.permute(sx, (0, 2, 1, 3))                                          # (nc, H, cs, P)
    intra = _dot(_op(cbk, dt), _op(xh, dt, exact=True))                     # (nc, H, cs, P)
    Chh = no.permute(sCh, (0, 2, 1, 3))                                        # (nc, H, cs, N)
    rows = []
    for c in range(nc):
        acc0 = _zeros((H, cs, P), dev)
        for j, (s, e) in enumerate(seqs):
            if not ((s < (c + 1) * cs) and (e > c * cs)):
                continue
            c0 = s // cs
            # prev states: the state-passing output (stored in the input dtype) or the fp32 initial state, both cast
            # to the input dtype before the dot
            prev = states_in[(j, c)] if (has_init and c == c0) else _store(states_in[(j, c)], dt)  # init: exact
            T = _dot(_op(no.getitem(Chh, (c,)), dt, exact=True), _op(no.permute(prev, (0, 2, 1)), dt, exact=True))
            dAc = no.getitem(dAh, (c,))                                        # (H, cs)
            off = s - c * cs
            if c == c0 and off > 0:
                arg = no.sub(dAc, no.getitem(dAh, (c, slice(None), slice(off - 1, off))), "fp32")
            else:
                arg = dAc
            term = no.mul(T, no.getitem(no.exp(arg, "fp32", lib=FAST), (Ellipsis, None)), "fp32")
            rmask = (seq_c[c] == j)[None, :, None].expand(H, cs, P)
            acc0 = no.where(rmask, term, acc0)
        yc = no.add(acc0, no.getitem(intra, (c,)), "fp32")                     # (H, cs, P)
        rows.append(no.permute(yc, (1, 0, 2)))
    y = no.getitem(no.cat(rows, 0), (slice(0, L),))
    # 6. final states: varlen -> _chunk_state_varlen_kernel; batched -> state passing output
    finals = []
    for j, (s, e) in enumerate(seqs):
        c1 = (e - 1) // cs
        if not varlen:
            finals.append(states_in[(j, c1 + 1)] if (j, c1 + 1) in states_in else None)
            continue
        lo, hi = max(s, c1 * cs) - c1 * cs, e - c1 * cs
        last_ = no.getitem(dA_cs, (c1, slice(hi - 1, hi), slice(None)))        # (1, H)
        sck = no.mul(no.exp(no.sub(last_, no.getitem(dA_cs, (c1,)), "fp32"), "fp32", lib=FAST),
                     no.getitem(sdt, (c1,)), "fp32")                          # (cs, H)
        kmask = torch.zeros(cs, dtype=torch.bool, device=dev)
        kmask[lo:hi] = True
        sck = no.where(kmask[:, None].expand(cs, H), sck, no.const(0.0))
        bs1 = no.mul(no.getitem(sBh, (c1,)), no.getitem(sck, (Ellipsis, None)), "fp32")   # (cs, H, N)
        acc = _dot(no.permute(_op(no.getitem(sx, (c1,)), dt, exact=True), (1, 2, 0)),
                   no.permute(_op(bs1, dt), (1, 0, 2)))                        # (H, P, N)
        lastv = no.reshape(last_, (H,))
        if s < c1 * cs:
            past = _store(states_in[(j, c1)], dt)
            arg = lastv
        else:
            past = no.shadow(init[j])
            off = s - c1 * cs
            arg = no.sub(lastv, no.getitem(dA_cs, (c1, off - 1, slice(None))), "fp32") if off > 0 else lastv
        acc = no.add(acc, no.mul(past, no.reshape(no.exp(arg, "fp32", lib=FAST), (H, 1, 1)), "fp32"), "fp32")
        finals.append(acc)
    return y, finals


def ref_ssd(op, inp):
    dt = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}[inp["X"].dtype]
    X, dtv, A, B, C, cs = inp["X"], inp["dt"], inp["A"], inp["B"], inp["C"], inp["cs"]
    if op == "ssd":
        ys, fs = [], []
        for b in range(X.shape[0]):
            y, fin = _stream(X[b], dtv[b], A, B[b], C[b], cs, dt, [(0, X.shape[1])], None, False, False)
            ys.append(y)
            fs.append(fin[0])
        return dict(y=_store(_stack0(ys), dt), final=_stack0(fs))
    cu = inp["cu"].tolist()
    seqs = [(cu[j], cu[j + 1]) for j in range(len(cu) - 1)]
    y, fins = _stream(X[0], dtv[0], A, B[0], C[0], cs, dt, seqs, inp["init"], True, True)
    return dict(y=no.getitem(_store(y, dt), (None,)), states=_store(_stack0(fins), dt))


# ---------------------------------------------------------------------------- library tolerances (parsed)
def parse_test_tolerances(root_dir):
    """{test function: (itypes from parametrize, [(condition source or None, atol, rtol, line)])} from the commit's test."""
    path = os.path.join(root_dir, "tests", "kernels", "mamba", "test_mamba_ssm_ssd.py")
    with open(path) as f:
        src = f.read()
    tree = ast.parse(src)
    out = {}
    for fn in tree.body:
        if not (isinstance(fn, ast.FunctionDef) and fn.name.startswith("test_mamba_chunk_scan")):
            continue
        itypes = []
        for d in fn.decorator_list:
            if isinstance(d, ast.Call) and ast.unparse(d.func).endswith("parametrize") and \
                    isinstance(d.args[0], ast.Constant) and d.args[0].value == "itype":
                itypes = [ast.unparse(e) for e in d.args[1].elts]
        rules = []
        for node in ast.walk(fn):
            if isinstance(node, ast.If):
                for branch, cond in ((node.body, ast.unparse(node.test)), (node.orelse, None)):
                    for st in branch:
                        if isinstance(st, ast.Assign) and ast.unparse(st.targets[0]).replace(" ", "").strip("()") == "atol,rtol":
                            a, r = (float(ast.literal_eval(e)) for e in st.value.elts)
                            rules.append((cond, a, r, st.lineno))
        out[fn.name] = (itypes, rules)
    return out


def tolerance_for(parsed, op, dt, shape, commit_tag):
    fn = "test_mamba_chunk_scan_single_example" if op == "ssd" else "test_mamba_chunk_scan_cont_batch"
    itypes, rules = parsed[fn]
    tname = {"bf16": "torch.bfloat16", "fp16": "torch.float16", "fp32": "torch.float32"}[dt]
    if tname not in itypes:
        return None
    if op == "ssd":
        env = dict(torch=torch, itype=DTYPES[dt], seqlen=shape[1], chunk_size=shape[6])
    else:
        env = dict(torch=torch, itype=DTYPES[dt], seqlen=sum(shape[5]), chunk_size=shape[0])
    for cond, a, r, line in rules:
        if cond is None or eval(cond, {}, env):
            return (a, r, f"{commit_tag} test_mamba_ssm_ssd.py:{line} ({fn}{'' if cond is None else ', ' + cond})")
    return None


# ---------------------------------------------------------------------------- subject adapter
class VllmSSD:
    name = "vllm_ssd"
    title = "Task 2b: mutation testing of vLLM Mamba2 SSD"
    kinds = KINDS
    shapes = SHAPES
    probe_shapes = PROBE_SHAPES
    degen_ops = ()
    config = ("mamba_chunk_scan_combined, D=None, z=None, dt_softplus=False; ssd: batched, no initial states, "
              "return_final_states; ssd_varlen: continuous batching with initial states, chunk_indices/offsets from "
              "_query_start_loc_to_chunk_indices_offsets, return_varlen_states")
    profiles = (f"tl.exp = triton_fast; tl.dot: fp32 accumulation acc_mode {ACC_MODE} "
                f"({'Step 0 calibration via NUMORACLE_ACC_MODE' if os.environ.get('NUMORACLE_ACC_MODE') else 'built-in default; no Step 0 value supplied'}); "
                "fp32 operands: tf32 conversion as calibrated on the device (see notes)")

    def __init__(self, args):
        root = args.vllm_dir
        self.fix = VL.ensure_checkout(root, VL.FIX_SHA)
        self.base = VL.ensure_checkout(root, VL.BASE_SHA)
        self.upstream = VL.ensure_checkout(root, PR23279_SHA)
        self.ops = ["ssd", "ssd_varlen"]
        self.ci_fn = VL.chunk_indices_offsets_fn(self.fix)
        self.ssd_min = VL.torch_reference_fns(self.fix)
        self.tol_fix = parse_test_tolerances(self.fix)
        self.tol_base = parse_test_tolerances(self.base)
        self.tf32 = calibrate_tf32(getattr(args, "device", "cpu"))
        TF32["mode"] = self.tf32["mode"]
        self.notes = ["launch configs pinned per kernel (no autotuning): " +
                      "; ".join(f"{k} {v}" for k, v in VL.PINS.items()),
                      f"tl.dot fp32 operands: tf32 conversion '{self.tf32['mode']}' ({self.tf32['how']}); rn = rounded to "
                      "nearest (numoracle cast), rz = truncated (deterministic bound 2 u_tf32 |z|), ieee = exact",
                      "real bug = the pre-fix base commit 1891a265 (PR #21783); library@base = the base commit's own test "
                      "tolerance for the same case",
                      "probe phase = layouts where a sequence that starts inside a chunk continues into the next chunk: "
                      "the post-fix kernel 46ae7f66 is still wrong there (residual bug, fixed upstream by PR #23279, "
                      "e0413141, 2025-09-08, first release v0.10.2); the upstream fix is the correct kernel of the probe"]
        self._mut = None

    def commits(self):
        return {"vLLM post-fix (correct kernel)": VL.FIX_SHA, "vLLM pre-fix base (real bug)": VL.BASE_SHA,
                "vLLM PR #23279 (probe control)": PR23279_SHA}

    def shape_label(self, op, shape):
        return shape_label(op, shape)

    def lib_tol(self):
        return {}

    def lib_tol_for(self, op, dt, shape):
        return tolerance_for(self.tol_fix, op, dt, shape, "post-fix")

    # elements the commit's tests actually compare: single example -> the last time step of y and the last head of the
    # final states; continuous batching -> head 0, headdim 0 of y at every position (varlen states are not compared)
    TEST_ELEMENTS = {"ssd": {"y": (slice(None), -1), "final": (slice(None), -1)},
                     "ssd_varlen": {"y": (0, slice(None), 0, 0)}}

    def extra_oracles(self, op, dt, shape):
        """library@base: the pre-fix commit's test tolerance on every element; test@fix / test@base: the post-fix /
        pre-fix tolerance on the elements the test compares (the test as written)."""
        out = []
        tb = tolerance_for(self.tol_base, op, dt, shape, "pre-fix")
        tf = tolerance_for(self.tol_fix, op, dt, shape, "post-fix")
        if tb:
            out.append(("library@base", tb[0], tb[1], None))
        if tf:
            out.append(("test@fix", tf[0], tf[1], self.TEST_ELEMENTS[op]))
        if tb:
            out.append(("test@base", tb[0], tb[1], self.TEST_ELEMENTS[op]))
        return out

    def lib_tol_table(self):
        """[op, shape, phase, dtype, post-fix atol, rtol, source, pre-fix atol, rtol, source] per instance type."""
        rows = []
        for op in self.ops:
            for phase, shapes in (("main", self.shapes[op]), ("probe", self.probe_shapes.get(op, []))):
                for sh in shapes:
                    for dt in ("bf16", "fp16", "fp32"):
                        t = self.lib_tol_for(op, dt, sh)
                        b = tolerance_for(self.tol_base, op, dt, sh, "pre-fix")
                        rows.append([op, shape_label(op, sh), phase, dt] +
                                    ([t[0], t[1], t[2]] if t else [None, None, "no entry for this dtype"]) +
                                    ([b[0], b[1], b[2]] if b else [None, None, "no entry for this dtype"]))
        return rows

    def _all_mutants(self, cap):
        if self._mut is not None:
            return self._mut
        from experiments import mutations as MU
        out = []
        for short, fname in FILES.items():
            src = VL.read_kernel_source(self.fix, fname)
            cfg = dict(COMMON_CFG, **MUT_CFG[short])
            for m in MU.generate("ssd", src, cap=cap, cfg=cfg, file=fname):
                m.name = f"{short}:{m.name}"
                out.append(m)
        for k, (kern, pin) in enumerate(ALT_PINS.items()):
            out.append(Mutant("ssd", f"E-config#{k}", "E-config", "equivalent", kern, 0,
                              f"pin {kern} to {pin}", repr({kern: pin}), "pins"))
        out.append(Mutant("ssd", "PR21783-base", "REAL", "realbug", "_chunk_scan_fwd_kernel", 0,
                          "pre-fix base 1891a265: dA_cs boundary loaded at pid_m*BLOCK_SIZE_M + c_off - 1", "", "commit"))
        self._mut = out
        return out

    def mutants(self, op, cap):
        import copy
        out = []
        for m in self._all_mutants(cap):
            m2 = copy.copy(m)
            m2.op = op
            out.append(m2)
        return out

    def probe_variants(self, op):
        """Extra variant of the probe phase: the upstream fix of the residual bug, the correct kernel there."""
        return [Mutant(op, "upstream fix (PR #23279)", "CONTROL", "control", "_state_passing_fwd_kernel", 0,
                       "vLLM e0413141 (PR #23279, merged 2025-09-08, first release v0.10.2): the state passing decays the "
                       "initial state from the sequence start; correct on the probe layouts", "", "control")]

    def load(self, op, m):
        tag = "fix" if m is None else re.sub(r"\W", "_", m.name)
        if m is None:
            return VL.load_ssd(self.fix, tag="fix")
        if m.kind == "control":
            return VL.load_ssd(self.upstream, tag="pr23279")
        if m.kind == "realbug":
            return VL.load_ssd(self.base, tag="base")
        if m.file == "pins":
            return VL.load_ssd(self.fix, pins=ast.literal_eval(m.source), tag=tag)
        return VL.load_ssd(self.fix, sources={m.file: m.source}, tag=tag)

    def make_inputs(self, op, shape, dt, seed, kind, device):
        return make_inputs(op, shape, dt, seed, kind, device, self.ci_fn)

    def run_kernel(self, mod, op, inp):
        return run_kernel(mod, op, inp)

    def torch_ref(self, op, inp):
        return torch_ref(self.ssd_min, op, inp)

    def numoracle_ref(self, op, inp):
        return ref_ssd(op, inp)

    def reduction_length(self, op, shape):
        if op == "ssd":
            return max(shape[6], shape[5])
        return max(shape[0], shape[4])
