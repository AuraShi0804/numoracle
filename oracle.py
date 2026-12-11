"""Premise test: can probabilistic rounding-error theory give SOUND and TIGHT test oracles for
low-precision ML kernels, where hand-picked tolerances are either too loose (bugs pass) or too
tight (flaky)?

Oracle ("ours"): an elementwise bound B derived from the op's specification only (input data,
formats, accumulation precision) with a family-wise false-alarm probability <= DELTA:
  * accumulation in fp32: Higham-Mary (SISC 2019) probabilistic bound, union over outputs
  * rounding of outputs / scales: worst-case unit roundoff
  * block-scaled quantization (NVFP4 / MXFP4) and P-rounding in attention: Hoeffding over
    per-term error bounds that are relative to the BLOCK scale, not to each element
  * quantized outputs (RMSNorm + dynamic FP8): Bernstein bounds on the number of one-step flips
    caused by legitimate reduction-order differences (scale flips handled per row)
Library policies are the tolerances people actually use (torch defaults, atol=rtol=1e-2 / 1e-1,
tokenspeed's old K-scaled FP8 tolerance, vLLM's RMSNorm-quant rule, FlashAttention's
'2x the error of a naive bf16 baseline', cosine similarity for FP4).
"""
import json, math, os, sys, time
import torch
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SMALL = os.environ.get("SMALL") == "1"
MEDIUM = os.environ.get("MEDIUM") == "1"
DELTA = 1e-6
U = dict(bf16=2.0 ** -8, fp16=2.0 ** -11, fp32=2.0 ** -24, e4m3=2.0 ** -4)
BF16, F64 = torch.bfloat16, torch.float64
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


def set_rpr(flag):
    """cuBLAS split-K 'reduced precision reduction' (PyTorch default: allowed)."""
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = flag
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = flag


set_rpr(False)


# ----------------------------------------------------------------------------- bound helpers
def gamma_t(n, N, u=U["fp32"]):
    """Higham-Mary probabilistic gamma: |error| <= gamma_t * sum|terms| for all N outputs w.p. 1-DELTA."""
    lam = math.sqrt(2 * math.log(2 * n * N / DELTA)) / (1 - u)
    return math.expm1(lam * math.sqrt(n) * u + n * u * u / (1 - u))


def lam_hoeff(N):
    return math.sqrt(2 * math.log(2 * N / DELTA))


def bernstein(mu, L, d):
    """Upper bound on a sum of independent [0, L] variables with mean mu and variance <= L*mu."""
    t = math.log(1 / d)
    return mu + math.sqrt(2 * L * mu * t) + L * t / 3


# ----------------------------------------------------------------------------- rounding helpers
def rn(x, dt):
    return x.to(dt).to(x.dtype)


def rz_bf16(x32):
    return (x32.contiguous().view(torch.int32) & -65536).view(torch.float32)


F8 = {"e4m3": (torch.float8_e4m3fn, 448.0)}


def q8(x, fmt="e4m3"):
    dt, mx = F8[fmt]
    return x.clamp(-mx, mx).to(dt).to(x.dtype)


def rz_e4m3(x):
    a = x.abs().clamp(max=448.0)
    e = torch.floor(torch.log2(a.clamp_min(2.0 ** -9))).clamp(min=-6)
    sp = torch.exp2(e - 3)
    return torch.sign(x) * torch.floor(a / sp) * sp


def step_e4m3(v):
    a = v.abs()
    e = torch.floor(torch.log2(a.clamp_min(2.0 ** -6)))
    return torch.exp2(e - 3)


def ulp_bf16(y):
    return torch.exp2(torch.floor(torch.log2(y.abs().clamp_min(1e-30))) - 7)


_G = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_EVEN = [True, False, True, False, True, False, True, False]


def q_e2m1(r, mode="rn"):
    g = torch.tensor(_G, device=r.device, dtype=r.dtype)
    ev = torch.tensor(_EVEN, device=r.device)
    a = r.abs().clamp(max=6.0).contiguous()
    hi = torch.searchsorted(g, a, right=False).clamp(max=7)
    lo = (hi - 1).clamp(min=0)
    glo, ghi = g[lo], g[hi]
    if mode == "trunc":
        pick = torch.where(ghi == a, ghi, glo)
    else:
        dlo, dhi = a - glo, ghi - a
        pick = torch.where((dhi < dlo) | ((dhi == dlo) & ev[hi]), ghi, glo)
    return torch.sign(r) * pick


def e2m1_err_bound(r, S):
    """Spec-level per-element error bound E and variance bound V for RN to E2M1 with scale S
    (relative to the BLOCK scale). In range: |e| <= half-spacing, V = E^2/3 (uniform);
    clipped (|r| > 6): deterministic error, V = E^2."""
    a = r.abs()
    hs = torch.where(a < 2, 0.25, torch.where(a < 4, 0.5, 1.0)).to(r.dtype)
    E = torch.where(a <= 6, hs * S, (a - 6) * S)
    V = torch.where(a <= 6, torch.where(a < 0.25, (a * S) ** 2, E * E / 3), E * E)
    return E, V


def nvfp4(x, block=16, mode="rn", scale_mode="rn", tail_bug=False):
    """x [R, K] float -> (dequantized x, per-element spec error bound). Two-level scale like NVFP4."""
    R, K = x.shape
    Kp = -(-K // block) * block
    xb = F.pad(x, (0, Kp - K)).view(R, Kp // block, block)
    g = (x.abs().amax() / (448.0 * 6.0)).clamp_min(1e-30)
    amax_b = xb.abs().amax(-1, keepdim=True)
    sb = (q8 if scale_mode == "rn" else rz_e4m3)(amax_b / (6.0 * g))
    sb = torch.where(sb == 0, torch.ones_like(sb), sb)
    if tail_bug and K % block and Kp // block > 1:
        sb = sb.clone(); sb[:, -1] = sb[:, -2]
    S = sb * g
    r = xb / S
    xh = (q_e2m1(r, mode) * S).view(R, Kp)[:, :K]
    E, V = e2m1_err_bound(r, S)
    return xh, E.view(R, Kp)[:, :K], V.view(R, Kp)[:, :K]


def mxfp4(x, block=32, mode="rn"):
    R, K = x.shape
    Kp = -(-K // block) * block
    xb = F.pad(x, (0, Kp - K)).view(R, Kp // block, block)
    amax_b = xb.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    S = torch.exp2(torch.floor(torch.log2(amax_b)) - 2)          # OCP MX: E8M0 scale, emax(E2M1)=2
    r = xb / S
    xh = (q_e2m1(r, mode) * S).view(R, Kp)[:, :K]
    E, V = e2m1_err_bound(r, S)
    return xh, E.view(R, Kp)[:, :K], V.view(R, Kp)[:, :K]


# ----------------------------------------------------------------------------- data
def gen(kind, shape, seed, std=1.0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "gauss":
        x = torch.randn(*shape, generator=g)
    elif kind == "t3":
        torch.manual_seed(seed)
        x = torch.distributions.StudentT(3.0).sample(shape) / math.sqrt(3.0)
    else:                                                          # LLM-like activations: 1% outlier channels x20
        x = torch.randn(*shape, generator=g)
        ch = torch.rand(shape[-1], generator=g) < 0.01
        x[..., ch] *= 20.0
    return (x * std).to(DEV)


# ----------------------------------------------------------------------------- policies
def p_close(atol, rtol):
    return lambda o, r, **k: bool(((o - r).abs() <= atol + rtol * r.abs()).all())


def p_cos(t):
    return lambda o, r, **k: float(F.cosine_similarity(o.flatten(), r.flatten(), dim=0)) >= t


def p_abs(fn):
    return lambda o, r, **k: bool(((o - r).abs() <= fn(**k)).all())


def p_aiter(uc, uo, K):
    def f(o, r, **k):
        fin = r[torch.isfinite(r)].abs()
        M = float(fin.max()) if fin.numel() else 0.0
        e = math.floor(math.log2(M)) if M > 0 else 0
        R = max(uc, uo, K * U["fp32"])
        A = 2.0 ** e * max(uc, 2 * uo, K * U["fp32"])
        return bool(((o - r).abs() <= A + R * r.abs()).all())
    return f


def p_ours(o, r, B=None, **k):
    return bool(((o - r).abs() <= B).all())


SLACK = 1.25                                                          # model slack on predicted variances


def moment(o, r, S2):
    """Mean squared standardized error; under the probabilistic model E[Z] <= 1/SLACK.
    Threshold from a Bernstein-type bound with a conservative effective sample size n/4."""
    z2 = ((o - r) ** 2 / S2.clamp_min(1e-300))
    Z = float(z2.mean())
    neff = z2.numel() / 4
    t = math.log(1 / DELTA)
    tau = 1 + math.sqrt(4 * t / neff) + 10 * t / neff
    return Z <= tau, Z


def ratio(o, r, B):
    return float(((o - r).abs() / B).max())


RECS = []
GRID_ATOL = [0.0, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
GRID_RTOL = [0.0, 5e-4, 1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 8e-3, 1e-2, 1.6e-2, 2e-2, 3e-2, 5e-2, 1e-1]


def record(exp, variant, kind, passes, rat, meta):
    RECS.append(dict(exp=exp, variant=variant, kind=kind, passes=passes, ratio=rat, meta=meta))


def evaluate(exp, variant, kind, out, ref, B, policies, meta, S2=None, **kw):
    o, r = out.to(F64), ref.to(F64)
    passes = {n: f(o, r, B=B, **kw) for n, f in policies.items()}
    passes["ours-max"] = p_ours(o, r, B=B)
    Z = None
    if S2 is not None:
        passes["ours-moment"], Z = moment(o, r, SLACK * S2)
    passes["ours"] = all(v for k, v in passes.items() if k.startswith("ours-"))
    err, rel = (o - r).abs(), r.abs()
    need = []                                   # smallest rtol that passes, for each atol in the grid
    for a in GRID_ATOL:
        x = (err - a).clamp(min=0)
        q = torch.where(x > 0, x / rel.clamp_min(1e-300), torch.zeros_like(x))
        need.append(float(q.max()))
    cos = float(F.cosine_similarity(o.flatten(), r.flatten(), dim=0))
    record(exp, variant, kind, passes, ratio(o, r, B), dict(meta, Z=Z, need_rtol=need, cos=cos))


def ulp_safe(y):
    return ulp_bf16(y.abs() * (1 + 2.0 ** -7))


# ============================================================================ E1: bf16 GEMM (cuBLAS + variants)
def e1():
    shapes = [(8, 256, 64), (16, 260, 32)] if SMALL else [(32, 2048, 512), (32, 2052, 256)] if MEDIUM else \
        [(64, 4096, 4096), (512, 4096, 2048), (256, 12288, 1024), (128, 4100, 1024)]
    data = ["gauss", "t3", "outlier"]
    seeds = [0, 1] if SMALL else [0, 1, 2]
    pol0 = {"torch_default": p_close(1e-5, 1.6e-2), "atol=rtol=1e-2": p_close(1e-2, 1e-2), "atol=rtol=1e-3": p_close(1e-3, 1e-3)}
    for (M, K, N) in shapes:
      pol = dict(pol0, **{"aiter #5031 formula": p_aiter(U["bf16"], U["bf16"], K)})
      if True:
          for d in data:
              for sd in seeds:
                  A = gen(d, (M, K), sd).to(BF16)
                  Bw = gen("gauss", (K, N), sd + 100, 0.02).to(BF16)
                  s = (0.5 + 1.5 * torch.rand(N, generator=torch.Generator().manual_seed(sd))).to(DEV)
                  A64, B64 = A.to(F64), Bw.to(F64)
                  y = A64 @ B64
                  Sabs = A64.abs() @ B64.abs()
                  g = gamma_t(K + 2, M * N)
                  acc32 = A.float() @ Bw.float()
                  meta = dict(M=M, K=K, N=N, data=d, seed=sd)
                  # plain GEMM
                  Bnd = g * Sabs + U["bf16"] * (y.abs() + g * Sabs)
                  S2 = ulp_safe(y) ** 2 / 12 + K * (U["fp32"] * Sabs) ** 2 / 3
                  variants = {"cuBLAS bf16": ("correct", lambda: A @ Bw),
                              "fp32 accumulate": ("correct", lambda: acc32.to(BF16)),
                              "BUG truncating output cast": ("bug", lambda: rz_bf16(acc32)),
                              "BUG bf16 accumulation (8 chunks)": ("bug", lambda: chunked_bf16(A, Bw, 8))}
                  if K % 64:
                      t = K % 64
                      variants["BUG tail tile dropped"] = ("bug", lambda: (A[:, :K - t].float() @ Bw[:K - t].float()).to(BF16))
                  for name, (kind, fn) in variants.items():
                      evaluate("E1 bf16 GEMM", name, kind, fn(), y, Bnd, pol, meta, S2=S2)
                  if DEV == "cuda":
                      set_rpr(True)
                      evaluate("E1 bf16 GEMM", "cuBLAS with PyTorch default reduced-precision reduction", "info", A @ Bw, y, Bnd, pol, meta, S2=S2)
                      set_rpr(False)
                  # scaled GEMM (per-column dequant scale applied after accumulation)
                  ys = y * s.to(F64)
                  Bs = (g * Sabs + 2 * U["fp32"] * y.abs()) * s.to(F64)
                  Bs = Bs + U["bf16"] * (ys.abs() + Bs)
                  S2s = ulp_safe(ys) ** 2 / 12 + K * (U["fp32"] * Sabs * s.to(F64)) ** 2 / 3 + (2 * U["fp32"] * ys) ** 2 / 3
                  evaluate("E1 bf16 GEMM", "scaled: fp32 scale apply", "correct", (acc32 * s).to(BF16), ys, Bs, pol, meta, S2=S2s)
                  evaluate("E1 bf16 GEMM", "BUG scaled: scale applied in bf16 (tokenspeed)", "bug",
                           rn(rn(acc32, BF16) * rn(s, BF16), BF16), ys, Bs, pol, meta, S2=S2s)


def chunked_bf16(A, Bw, nc):
    K = A.shape[1]
    acc = torch.zeros(A.shape[0], Bw.shape[1], device=A.device, dtype=BF16)
    for c in torch.arange(K).chunk(nc):
        acc = (acc.float() + (A[:, c].float() @ Bw[c].float()).to(BF16).float()).to(BF16)
    return acc


# ============================================================================ E2: FP8 E4M3 GEMM (hardware _scaled_mm on Blackwell/Hopper)
def scaled_mm(A8, B8, sa, sb, out_dtype=BF16, fast=False):
    if DEV == "cuda":
        try:
            return torch._scaled_mm(A8, B8.t(), scale_a=sa, scale_b=sb, out_dtype=out_dtype, use_fast_accum=fast)
        except Exception as ex:
            if not getattr(scaled_mm, "warned", False):
                print("  (_scaled_mm unavailable, emulating FP8 GEMM with fp32 accumulation):", repr(ex)[:120]); scaled_mm.warned = True
    return ((A8.float() @ B8.float().t()) * sa * sb).to(out_dtype)


def e2():
    shapes = [(8, 256, 64), (16, 272, 32)] if SMALL else [(32, 2048, 512), (32, 2064, 256)] if MEDIUM else \
        [(64, 4096, 4096), (512, 4096, 2048), (256, 12288, 1024), (128, 4112, 1024)]
    seeds = [0, 1] if SMALL else [0, 1, 2]
    hw = None
    for (M, K, N) in shapes:
        for d in ["gauss", "outlier"]:
            for sd in seeds:
                A = gen(d, (M, K), sd)
                W = gen("gauss", (N, K), sd + 100, 0.02)
                sa = (A.abs().amax() / 448.0).float().reshape(())
                sb = (W.abs().amax() / 448.0).float().reshape(())
                A8 = (A / sa).clamp(-448, 448).to(torch.float8_e4m3fn)
                W8 = (W / sb).clamp(-448, 448).to(torch.float8_e4m3fn)
                Ah, Wh = A8.to(F64) * sa.double(), W8.to(F64) * sb.double()
                y = Ah @ Wh.t()
                Sabs = Ah.abs() @ Wh.abs().t()
                g = gamma_t(K + 3, M * N)
                Bnd = g * Sabs + 3 * U["fp32"] * y.abs()
                Bnd = Bnd + U["bf16"] * (y.abs() + Bnd)
                S2 = ulp_safe(y) ** 2 / 12 + K * (U["fp32"] * Sabs) ** 2 / 3 + (3 * U["fp32"] * y) ** 2 / 3
                t_old = max(0.005 * max(K, 1) / 128.0, 0.015)
                pol = {"atol=rtol=1e-1": p_close(1e-1, 1e-1), "tokenspeed old (atol=rtol=max(.005K/128,.015))": p_close(t_old, t_old),
                       "atol=rtol=1e-2": p_close(1e-2, 1e-2), "tokenspeed new (atol=rtol=1.5e-2)": p_close(1.5e-2, 1.5e-2),
                       "aiter #5031 formula": p_aiter(U["e4m3"], U["bf16"], K)}
                meta = dict(M=M, K=K, N=N, data=d, seed=sd)
                out = scaled_mm(A8, W8, sa, sb)
                hw = hw if hw is not None else (DEV == "cuda" and not getattr(scaled_mm, "warned", False))
                evaluate("E2 FP8 GEMM", "_scaled_mm (hardware)", "correct", out, y, Bnd, pol, meta, S2=S2)
                if DEV == "cuda":
                    evaluate("E2 FP8 GEMM", "_scaled_mm use_fast_accum=True", "info", scaled_mm(A8, W8, sa, sb, fast=True), y, Bnd, pol, meta, S2=S2)
                one = torch.ones((), device=DEV)
                acc = scaled_mm(A8, W8, one, one, out_dtype=torch.float32)
                evaluate("E2 FP8 GEMM", "BUG scales applied in bf16 (tokenspeed)", "bug",
                         rn(rn(acc, BF16) * rn(sa * sb, BF16), BF16), y, Bnd, pol, meta, S2=S2)
                part = [(A8[:, c].float() @ W8[:, c].float().t()) * sa * sb for c in torch.arange(K, device=A8.device).split(128)]
                a16 = torch.zeros_like(part[0]).half()
                for p_ in part:
                    a16 = (a16.float() + p_.half().float()).half()
                evaluate("E2 FP8 GEMM", "BUG fp16 accumulator across 128-wide tiles", "bug", a16.to(BF16), y, Bnd, pol, meta, S2=S2)
                if K % 128:
                    t = K % 128
                    evaluate("E2 FP8 GEMM", "BUG last partial K-tile skipped", "bug",
                             scaled_mm(A8[:, :K - t].contiguous(), W8[:, :K - t].contiguous(), sa, sb), y, Bnd, pol, meta, S2=S2)
    return hw


# ============================================================================ E3: block-scaled FP4 (NVFP4 / MXFP4), accuracy oracle vs full precision
def quant_var(A, Bt, VA, VB):
    a2, b2 = A.to(F64) ** 2, Bt.to(F64) ** 2
    va, vb = VA.to(F64), VB.to(F64)
    return a2 @ vb.t() + va @ b2.t() + va @ vb.t()


def quant_bound(A, Bt, EA, EB, Ah, Bh, N):
    """Hoeffding bound on sum_k (ah*bh - a*b) with per-element bounds EA, EB, plus fp32 accumulation & bf16 output."""
    a, b = A.to(F64).abs(), Bt.to(F64).abs()
    ea, eb = EA.to(F64), EB.to(F64)
    s2 = (a * a) @ (eb * eb).t() + (ea * ea) @ (b * b).t() + (ea * ea) @ (eb * eb).t() \
        + 2 * (a * ea) @ (eb * b).t() + 2 * (a * ea) @ (eb * eb).t() + 2 * (ea * ea) @ (b * eb).t()
    hq = lam_hoeff(N) * s2.clamp_min(0).sqrt()
    wc = a @ eb.t() + ea @ b.t() + ea @ eb.t()                         # worst case
    K = A.shape[1]
    acc = gamma_t(K + 2, N) * (Ah.to(F64).abs() @ Bh.to(F64).abs().t())
    return hq, wc, acc


def e3():
    shapes = [(8, 256, 32), (8, 260, 32)] if SMALL else [(32, 2048, 512), (32, 2052, 256)] if MEDIUM else \
        [(64, 4096, 512), (128, 4100, 512), (64, 12288, 256)]
    seeds = [0, 1] if SMALL else [0, 1, 2]
    pol0 = {"cos>=0.99": p_cos(0.99), "cos>=0.98": p_cos(0.98), "atol=rtol=1e-1": p_close(1e-1, 1e-1)}
    CMP = {}
    for (M, K, N) in shapes:
        for d in ["gauss", "t3", "outlier"]:
            for sd in seeds:
                A = gen(d, (M, K), sd)
                Wt = gen("t3" if d == "t3" else "gauss", (N, K), sd + 100, 0.02)
                y = A.to(F64) @ Wt.to(F64).t()
                meta = dict(M=M, K=K, N=N, data=d, seed=sd)
                pol = dict(pol0, **{"aiter #5031 formula": p_aiter(2.0 ** -2, U["bf16"], K)})
                for fmt, qf in (("NVFP4", nvfp4), ("MXFP4", mxfp4)):
                    Ah, EA, VA = qf(A); Wh, EW, VW = qf(Wt)
                    hq, wc, acc = quant_bound(A, Wt, EA, EW, Ah, Wh, M * N)
                    S2 = quant_var(A, Wt, VA, VW) + ulp_safe(y.abs() + hq) ** 2 / 12 + K * (U["fp32"] * (Ah.to(F64).abs() @ Wh.to(F64).abs().t())) ** 2 / 3
                    # classical per-element model: |error| <= u*|x| with u(E2M1)=1/4 (ignores block scale)
                    hq_cl, _, _ = quant_bound(A, Wt, 0.25 * A.abs(), 0.25 * Wt.abs(), Ah, Wh, M * N)
                    def full(q):
                        b = q + acc
                        return b + U["bf16"] * (y.abs() + b)
                    Bnd, Bcl, Bwc = full(hq), full(hq_cl), full(wc)
                    out = (Ah.float() @ Wh.float().t()).to(BF16).to(F64)
                    S2cl = quant_var(A, Wt, (0.25 * A.abs()) ** 2 / 3, (0.25 * Wt.abs()) ** 2 / 3) + ulp_safe(y.abs() + hq) ** 2 / 12
                    _, Zo = moment(out, y, SLACK * S2); _, Zc = moment(out, y, SLACK * S2cl)
                    CMP.setdefault(fmt, []).append(dict(ours=ratio(out, y, Bnd), classical=ratio(out, y, Bcl), worst=ratio(out, y, Bwc),
                                                        Z_ours=Zo, Z_classical=Zc))
                    evaluate(f"E3 {fmt} (block-scaled FP4)", f"{fmt} correct (spec)", "correct", out, y, Bnd, pol, meta, S2=S2)
                    if fmt == "NVFP4":
                        bugs = {"BUG E2M1 rounding truncates": nvfp4(A, mode="trunc")[0], "BUG block size 32 (spec says 16)": nvfp4(A, block=32)[0],
                                "BUG scale rounded toward zero": nvfp4(A, scale_mode="rz")[0]}
                        if K % 16:
                            bugs["BUG tail block reuses previous scale"] = nvfp4(A, tail_bug=True)[0]
                        for name, Ab in bugs.items():
                            evaluate(f"E3 {fmt} (block-scaled FP4)", name, "bug", (Ab.float() @ Wh.float().t()).to(BF16), y, Bnd, pol, meta, S2=S2)
    return CMP


# ============================================================================ E4: fused RMSNorm + dynamic per-token FP8 quant (flips)
def rmsq(x, w, eps=1e-6, order="ref", acc="fp32", scale="token", amax_from="bf16", eps_after=False):
    xf = x.float()
    R, K = xf.shape
    if order == "ref":
        var = xf.pow(2).mean(-1, keepdim=True)
    elif acc == "fp32":
        var = (xf * xf).view(R, -1, 128).sum(-1).sum(-1, keepdim=True) / K
    else:                                                          # bf16 accumulator across 128-wide chunks
        parts = (xf * xf).view(R, -1, 128).sum(-1)
        v = torch.zeros(R, 1, device=x.device, dtype=BF16)
        for j in range(parts.shape[1]):
            v = (v.float() + parts[:, j:j + 1].to(BF16).float()).to(BF16)
        var = v.float() / K
    inv = (torch.rsqrt(var) + eps) if eps_after else torch.rsqrt(var + eps)
    y = xf * inv * w.float()
    yb = y.to(BF16).float()
    src = yb if amax_from == "bf16" else y
    amax = src.abs().amax(-1, keepdim=True) if scale == "token" else src.abs().amax().expand(R, 1)
    s = amax.clamp_min(1e-12) / 448.0
    q = (yb / s).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return q, s, y


FLIP_SLACK = 2.0


def flip_budget(y, s, K, d):
    """Expected one-step FP8 flips from legitimate reduction-order differences, and Bernstein budgets."""
    R = y.shape[0]
    # expected |relative difference| of y between two fp32 summation orders (probabilistic model):
    # sum of K squares, std of each order's relative error <= u*sqrt(K/3); two orders -> sqrt(2);
    # y = x * rsqrt(var) -> half of it, plus ~4 roundings in rsqrt/multiplies; E|N(0,s)| = 0.8 s.
    # FLIP_SLACK covers model error.
    s_var = math.sqrt(2) * U["fp32"] * math.sqrt(K / 3)
    eta = FLIP_SLACK * 0.8 * math.sqrt((s_var / 2) ** 2 + 4 * U["fp32"] ** 2 / 3)
    pb = (eta * y.abs() / ulp_bf16(y)).clamp(max=1)                  # P(bf16 rounding differs)
    v = (y.to(BF16).float() / s)
    pe = pb * (ulp_bf16(y) / s / step_e4m3(v)).clamp(max=1)          # P(fp8 element flips | scale unchanged)
    amax = y.abs().amax(-1, keepdim=True)
    cand = y.abs() >= amax - 2 * ulp_bf16(amax)
    ps = (pb * cand).sum(-1).clamp(max=1)                            # P(row scale changes)
    rs = (ulp_bf16(amax) / amax).squeeze(-1)
    pf = (rs[:, None] * v.abs() / step_e4m3(v)).clamp(max=1)         # P(element flips | scale changed)
    return pe, ps, pf


def e4():
    Rs, K = ([32], 1024) if SMALL else ([256], 4096) if MEDIUM else ([256, 1024], 4096)
    seeds = range(3) if SMALL else range(10)
    for R in Rs:
        for sd in seeds:
            x = gen("outlier", (R, K), sd).to(BF16)
            w = (1 + 0.1 * gen("gauss", (K,), sd + 7)).to(BF16)
            qr, sr, y = rmsq(x, w)
            pe, ps, pf = flip_budget(y, sr, K, DELTA)
            meta = dict(R=R, K=K, seed=sd)
            variants = {"correct (different reduction order)": ("correct", dict(order="kernel")),
                        "BUG bf16 accumulator for sum of squares": ("bug", dict(order="kernel", acc="bf16")),
                        "BUG scale from whole batch, not per token (vLLM #57016 class)": ("bug", dict(order="kernel", scale="batch")),
                        "BUG eps added after rsqrt": ("bug", dict(order="kernel", eps_after=True)),
                        "deviation: amax taken before bf16 rounding": ("info", dict(order="kernel", amax_from="fp32"))}
            for name, (kind, kw) in variants.items():
                qk, sk, _ = rmsq(x, w, **kw)
                rowflip = (sk != sr).squeeze(-1)
                diff = qk != qr
                step = (qk - qr).abs() / step_e4m3(torch.maximum(qk.abs(), qr.abs()).clamp_min(2.0 ** -9))
                one_step = bool((step[diff] <= 1.0 + 1e-6).all()) if diff.any() else True
                n_sf, n_diff = int(rowflip.sum()), int(diff.sum())
                # ours: scale flips within Bernstein budget, element flips within budget, every diff one step
                b_s = bernstein(float(ps.sum()), 1.0, DELTA / 3)
                mu_e = float((pe * (~rowflip)[:, None]).sum()) + float((pf * rowflip[:, None]).sum())
                b_e = bernstein(mu_e, 1.0, DELTA / 3)
                scale_ok = bool(((sk / sr - 1).abs() <= 2.5 * (ulp_bf16(sr * 448) / (sr * 448))).all())
                ours = (n_sf <= b_s) and (n_diff <= b_e) and one_step and scale_ok
                passes = {"exact match": n_diff == 0 and n_sf == 0,
                          "vLLM rule (PR #56117)": bool(((sk - sr).abs() <= 1e-2 * sr.abs()).all()) and one_step
                          and n_diff <= n_sf * K + (R * K) // 100_000 + 8,
                          "dequant atol=rtol=1e-1": bool(((qk * sk - qr * sr).abs() <= 0.1 + 0.1 * (qr * sr).abs()).all()),
                          "ours": ours}
                rat = max(n_sf / max(b_s, 1e-9), n_diff / max(b_e, 1e-9))
                record("E4 RMSNorm+FP8 quant", name, kind, passes, rat, dict(meta, scale_flips=n_sf, elem_flips=n_diff,
                                                                             budget_scale=b_s, budget_elem=b_e, one_step=one_step))


# ============================================================================ E5: attention (bf16), real SDPA + emulated variants
def attn_emul(q, k, v, scale, causal, P="bf16", denom="fp32", mask_shift=0):
    s = (q.float() @ k.float().transpose(-1, -2)) * scale
    L = s.shape[-1]
    if causal:
        i = torch.arange(L, device=s.device)
        s = s.masked_fill(i[None, :] > i[:, None] + mask_shift, float("-inf"))
    m = s.amax(-1, keepdim=True)
    p = torch.exp(s - m)
    if denom == "fp32":
        l = p.sum(-1, keepdim=True)
    else:
        l = torch.zeros_like(m).to(BF16)
        for c in p.split(64, dim=-1):
            l = (l.float() + c.sum(-1, keepdim=True).to(BF16).float()).to(BF16)
        l = l.float()
    Pq = p.to(BF16).float() if P == "bf16" else q8(p * 448.0) / 448.0
    return ((Pq @ v.float()) / l).to(BF16)


def e5():
    H, d = (2, 64) if SMALL else (4, 128) if MEDIUM else (8, 128)
    Ls = [32, 128] if SMALL else [256, 1024] if MEDIUM else [256, 2048]
    seeds = [0] if SMALL else [0, 1, 2]
    for L in Ls:
        for kind_d, qs in (("diffuse", 1.0), ("peaky", 3.0)):
            for sd in seeds:
                q = (gen("gauss", (1, H, L, d), sd) * qs).to(BF16)
                k = gen("gauss", (1, H, L, d), sd + 1).to(BF16)
                v = gen("gauss", (1, H, L, d), sd + 2).to(BF16)
                scale = 1 / math.sqrt(d)
                q64, k64, v64 = q.to(F64), k.to(F64), v.to(F64)
                s = (q64 @ k64.transpose(-1, -2)) * scale
                i = torch.arange(L, device=s.device)
                mask = i[None, :] > i[:, None]
                p = torch.softmax(s.masked_fill(mask, float("-inf")), -1)
                O = p @ v64
                N = H * L * d
                g_d, g_L = gamma_t(d + 2, N), gamma_t(2 * L, N)
                eps = (g_d * (q64.abs() @ k64.abs().transpose(-1, -2)) * scale + 2 * U["fp32"] * s.abs()).masked_fill(mask, 0)
                Es = eps.amax(-1, keepdim=True)
                pav = p @ v64.abs()
                T1 = Es * (pav + O.abs()) * (1 + 2 * Es)
                T2 = (g_L + 8 * U["fp32"]) * pav
                T3 = lam_hoeff(N) * U["bf16"] * ((p * p) @ (v64 * v64)).sqrt()
                T4 = g_L * pav * (1 + U["bf16"])
                T = T1 + T2 + T3 + T4
                Bnd = T + U["bf16"] * (O.abs() + T)
                S2 = (ulp_safe(p) ** 2 / 12) @ (v64 * v64) + ulp_safe(O.abs() + T) ** 2 / 12 + (T1 + T2 + T4) ** 2 / 3
                base = ((q @ k.transpose(-1, -2)) * scale).masked_fill(mask, float("-inf")).softmax(-1) @ v      # naive bf16
                base_err = float((base.to(F64) - O).abs().max())
                pol = {"atol=rtol=1e-2": p_close(1e-2, 1e-2), "torch_default": p_close(1e-5, 1.6e-2),
                       "aiter #5031 formula": p_aiter(U["bf16"], U["bf16"], L),
                       "FlashAttention rule (<=2x naive-bf16 error)": lambda o, r, **kw: float((o - r).abs().max()) <= 2 * base_err + 1e-5}
                meta = dict(L=L, H=H, d=d, data=kind_d, seed=sd)
                if DEV == "cuda":
                    try:
                        evaluate("E5 attention", "torch SDPA (hardware kernel)", "correct",
                                 F.scaled_dot_product_attention(q, k, v, is_causal=True), O, Bnd, pol, meta, S2=S2)
                    except Exception as ex:
                        print("  SDPA failed:", repr(ex)[:120])
                evaluate("E5 attention", "flash-style numerics (emulated)", "correct", attn_emul(q, k, v, scale, True), O, Bnd, pol, meta, S2=S2)
                evaluate("E5 attention", "BUG P stored as fp8", "bug", attn_emul(q, k, v, scale, True, P="e4m3"), O, Bnd, pol, meta, S2=S2)
                evaluate("E5 attention", "BUG softmax denominator in bf16", "bug", attn_emul(q, k, v, scale, True, denom="bf16"), O, Bnd, pol, meta, S2=S2)
                evaluate("E5 attention", "BUG softmax scale rounded to bf16", "bug",
                         attn_emul(q, k, v, float(torch.tensor(scale).to(BF16)), True), O, Bnd, pol, meta, S2=S2)
                evaluate("E5 attention", "BUG causal mask off by one", "bug", attn_emul(q, k, v, scale, True, mask_shift=1), O, Bnd, pol, meta, S2=S2)


# ============================================================================ report
def summarize(cmp, hw):
    exps = list(dict.fromkeys(r["exp"] for r in RECS))
    out = {"per_exp": {}}
    problems, sound_ok, tight_ok, flaky_all = [], True, 0, set()
    for e in exps:
        rs = [r for r in RECS if r["exp"] == e]
        pols = list(rs[0]["passes"].keys())
        libs = [p for p in pols if not p.startswith("ours")]
        print(f"\n=== {e} ===   (correct rows: false-alarm rate; BUG rows: detection rate)")
        print(f"{'variant':58s}" + "".join(f"{p[:22]:>24s}" for p in pols) + f"{'max err/bound':>15s}{'median Z':>10s}")
        corr = [r for r in rs if r["kind"] == "correct"]
        fa = {p: sum(not r["passes"][p] for r in corr) / max(1, len(corr)) for p in pols}
        flaky = {p for p in libs if fa[p] > 0.01}
        flaky_all |= {f"{e}: {p}" for p in flaky}
        rows = {}
        for vname in dict.fromkeys(r["variant"] for r in rs):
            vr = [r for r in rs if r["variant"] == vname]
            kind = vr[0]["kind"]
            rate = {p: sum((not r["passes"][p]) for r in vr) / len(vr) for p in pols}
            rat = sorted(r["ratio"] for r in vr)
            med = rat[len(rat) // 2]
            rows[vname] = dict(kind=kind, rate=rate, median_ratio=med, n=len(vr))
            tag = {"correct": "  ", "bug": "  ", "info": "i "}[kind]
            zs = sorted(r["meta"]["Z"] for r in vr if r["meta"].get("Z") is not None)
            zm = f"{zs[len(zs) // 2]:10.3g}" if zs else f"{'-':>10s}"
            print(f"{tag}{vname[:56]:56s}" + "".join(f"{rate[p]:24.0%}" for p in pols) + f"{med:15.3g}" + zm)
            if kind == "bug":
                good_libs = [p for p in libs if p not in flaky]
                best_lib = max((rate[p] for p in good_libs), default=0.0)
                if rate["ours"] >= 0.9 and best_lib <= 0.5:
                    problems.append(f"{e}: {vname} (ours {rate['ours']:.0%}, best non-flaky library policy {best_lib:.0%})")
        if fa["ours"] > 0:
            sound_ok = False
        zc = sorted(r["meta"]["Z"] for r in corr if r["meta"].get("Z") is not None)
        if zc:
            print(f"   moment oracle on correct runs: median Z {zc[len(zc) // 2]:.3f}, max Z {zc[-1]:.3f} (threshold ~1.0x; bugs push Z above it)")
        cr = [r["ratio"] for r in corr]
        med_c = sorted(cr)[len(cr) // 2] if cr else 0
        tight = med_c >= 0.1 or e.startswith("E4")
        tight_ok += tight
        print(f"   ours: false alarms {fa['ours']:.0%} on {len(corr)} correct runs; median max(err/bound) on correct runs {med_c:.3g}"
              f" -> bound is {1 / max(med_c, 1e-9):.1f}x the observed worst error" + ("" if tight else "  (LOOSE)"))
        if flaky:
            print("   flaky library policies (false alarms on CORRECT kernels): " + ", ".join(flaky))
        out["per_exp"][e] = rows
    if cmp:
        print("\n=== E3 error models on correct FP4 runs: median max(err/bound); >1 means the model is violated ===")
        for fmt, lst in cmp.items():
            for m in ("ours", "classical", "worst"):
                vals = sorted(x[m] for x in lst)
                viol = sum(x[m] > 1 for x in lst)
                print(f"   {fmt:6s} max-bound {m:10s} median {vals[len(vals) // 2]:.3g}   violated in {viol}/{len(lst)} runs")
            for m in ("Z_ours", "Z_classical"):
                vals = sorted(x[m] for x in lst)
                print(f"   {fmt:6s} moment    {m:12s} median Z {vals[len(vals) // 2]:.3g}, max {vals[-1]:.3g}  (a correct kernel must stay below ~1)")
        out["e3_models"] = cmp
    print(f"\nFP8 GEMM ran on real hardware: {hw}")
    print("\nGATES")
    print(f" G1 sound: ours never fires on a correct kernel                     -> {sound_ok}")
    print(f" G2 tight: bound within 10x of the observed error in {tight_ok}/{len(exps)} experiments (need >= 4)")
    print(f" G3 problem: bug classes ours catches (>=90%) but every non-flaky library policy misses (<=50%): {len(problems)} (need >= 3)")
    for p in problems:
        print("     -", p)
    print(f"    flaky library policies: {sorted(flaky_all) if flaky_all else 'none'}")
    if sound_ok and tight_ok >= 4 and len(problems) >= 3:
        v = "GO: hand-picked tolerances demonstrably miss bugs or flake, and a theory-derived oracle is sound, tight and catches them"
    elif not sound_ok:
        v = "INFORMATIVE FAILURE: the error model is violated by a correct kernel - find out which effect it misses before going on"
    elif len(problems) < 3:
        v = "KILL: existing tolerances already catch these bug classes (or ours cannot) - little practical gap"
    else:
        v = "MIXED: sound and useful, but too loose in some op families"
    print("VERDICT:", v)
    out.update(problems=problems, sound=sound_ok, tight=tight_ok, flaky=sorted(flaky_all), verdict=v, hw_fp8=hw)
    return out


def sweep():
    """Is the oracle more than 'a tighter tolerance'? For every experiment, search ALL uniform
    (atol, rtol) pairs and cosine thresholds WITH HINDSIGHT: keep those with zero false alarms on
    the correct kernels, then let each bug pick its own best one (very generous to the baseline)."""
    print("\n=== Hindsight sweep: best uniform tolerance with zero false alarms vs the derived oracle ===")
    out = {}
    beyond = []
    for e in dict.fromkeys(r["exp"] for r in RECS):
        if e.startswith("E4"):
            continue
        rs = [r for r in RECS if r["exp"] == e]
        corr = [r for r in rs if r["kind"] == "correct"]
        bugs = [v for v in dict.fromkeys(r["variant"] for r in rs if r["kind"] == "bug")]
        if not corr or not bugs:
            continue
        ok = lambda r, ai, rt: rt >= r["meta"]["need_rtol"][ai]
        zero_fa = [(ai, rt) for ai in range(len(GRID_ATOL)) for rt in GRID_RTOL if all(ok(c, ai, rt) for c in corr)]
        cos_t = min(c["meta"]["cos"] for c in corr)                                    # tightest zero-FA cosine threshold
        print(f"\n{e}: {len(zero_fa)} of {len(GRID_ATOL) * len(GRID_RTOL)} uniform (atol, rtol) pairs have zero false alarms")
        print(f"   {'bug class':56s}{'ours':>7s}{'best uniform (own pick)':>26s}{'best cosine':>13s}")
        for b in bugs:
            br = [r for r in rs if r["variant"] == b]
            det_ours = sum(not r["passes"]["ours"] for r in br) / len(br)
            best, arg = 0.0, None
            for ai, rt in zero_fa:
                d = sum(not ok(r, ai, rt) for r in br) / len(br)
                if d > best:
                    best, arg = d, (GRID_ATOL[ai], rt)
            dcos = sum(r["meta"]["cos"] < cos_t for r in br) / len(br)
            lab = f"{best:.0%}" + (f" @atol={arg[0]:g},rtol={arg[1]:g}" if arg else "")
            print(f"   {b[:56]:56s}{det_ours:7.0%}{lab:>26s}{dcos:13.0%}")
            out[f"{e}/{b}"] = dict(ours=det_ours, best_uniform=best, at=arg, best_cos=dcos)
            if det_ours >= 0.9 and max(best, dcos) <= 0.5:
                beyond.append(f"{e}: {b} (ours {det_ours:.0%}, best hindsight uniform {best:.0%}, best cosine {dcos:.0%})")
        # transfer: calibrate on one data distribution (as empirical calibration must), deploy on the others
        calib_kind = "diffuse" if e.startswith("E5") else "gauss"
        cal = [r for r in rs if r["meta"].get("data") == calib_kind]
        tst = [r for r in rs if r["meta"].get("data") != calib_kind]
        cc = [r for r in cal if r["kind"] == "correct"]; tc = [r for r in tst if r["kind"] == "correct"]
        cb = [r for r in cal if r["kind"] == "bug"]; tb = [r for r in tst if r["kind"] == "bug"]
        if cc and tc and tb:
            i5 = GRID_ATOL.index(1e-5)
            cands = {}
            # (a) empirical calibration, absolute: 1.5 x max abs error seen on calibration runs
            amax = max(max(r["meta"]["need_rtol"][0] * 0 + 0, 0) for r in cc)
            # need_rtol[...] encodes rtol at fixed atol; recover max abs error via the atol grid: smallest atol with need 0
            def max_abs(r):
                for ai, a in enumerate(GRID_ATOL):
                    if r["meta"]["need_rtol"][ai] == 0:
                        return a
                return float("inf")
            a_cal = 1.5 * max(max_abs(r) for r in cc)
            a_idx = min((ai for ai, a in enumerate(GRID_ATOL) if a >= a_cal), default=len(GRID_ATOL) - 1)
            cands["empirical abs (1.5x max err)"] = lambda r, ai=a_idx: r["meta"]["need_rtol"][ai] <= 0
            # (b) empirical calibration, relative at atol=1e-5
            r_cal = 1.5 * max(r["meta"]["need_rtol"][i5] for r in cc)
            cands["empirical rel (1.5x, atol 1e-5)"] = lambda r, rc=r_cal: r["meta"]["need_rtol"][i5] <= rc
            # (c) best grid pair on calibration data (zero FA there, max detection there)
            zf = [(ai, rt) for ai in range(len(GRID_ATOL)) for rt in GRID_RTOL if all(rt >= c["meta"]["need_rtol"][ai] for c in cc)]
            if zf:
                ai, rt = max(zf, key=lambda t: sum(t[1] < b["meta"]["need_rtol"][t[0]] for b in cb) if cb else -t[1])
                cands[f"tuned on calib (atol={GRID_ATOL[ai]:g},rtol={rt:g})"] = lambda r, ai=ai, rt=rt: rt >= r["meta"]["need_rtol"][ai]
            # (d) cosine threshold tuned on calibration correct runs
            ct = min(c["meta"]["cos"] for c in cc)
            cands[f"cosine tuned on calib (>= {ct:.6f})"] = lambda r, ct=ct: r["meta"]["cos"] >= ct
            print(f"   transfer (calibrate on {calib_kind} data, test on the other data kinds):")
            print(f"      {'method':52s}{'false alarms':>14s}{'bug detection':>15s}")
            fa_o = sum(not r["passes"]["ours"] for r in tc) / len(tc)
            de_o = sum(not r["passes"]["ours"] for r in tb) / len(tb)
            print(f"      {'ours (no calibration)':52s}{fa_o:14.0%}{de_o:15.0%}")
            tr = {"ours": (fa_o, de_o)}
            for n, f in cands.items():
                fa = sum(not f(r) for r in tc) / len(tc)
                de = sum(not f(r) for r in tb) / len(tb)
                print(f"      {n[:52]:52s}{fa:14.0%}{de:15.0%}")
                tr[n] = (fa, de)
            out[f"{e}/transfer"] = tr
    print("\nBug classes the derived oracle catches (>=90%) but NO zero-false-alarm uniform tolerance or cosine threshold")
    print("catches above 50%, even when each bug is allowed its own hindsight-best setting:")
    for b in beyond:
        print("   -", b)
    print(f"   -> {len(beyond)} classes. Rows not listed are cases a well-tuned scalar tolerance could also catch.")
    return dict(per_bug=out, beyond=beyond)


def main(path):
    t0 = time.time()
    print(f"device {DEV}" + (f" ({torch.cuda.get_device_name()})" if DEV == "cuda" else "") + f", torch {torch.__version__}, delta={DELTA}")
    e1(); print(f"E1 done ({time.time() - t0:.0f}s)", flush=True)
    hw = e2(); print(f"E2 done ({time.time() - t0:.0f}s)", flush=True)
    cmp = e3(); print(f"E3 done ({time.time() - t0:.0f}s)", flush=True)
    e4(); print(f"E4 done ({time.time() - t0:.0f}s)", flush=True)
    e5(); print(f"E5 done ({time.time() - t0:.0f}s)", flush=True)
    res = summarize(cmp, hw)
    res["sweep"] = sweep()
    res["records"] = RECS
    json.dump(res, open(path, "w"), indent=1, default=str)
    print(f"saved {path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "oracle.json")
