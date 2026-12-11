"""Main-spec acceptance suite (CPU): every reference op vs EMULATED low-precision kernels, 200 trials over
{gaussian, student-t(3), 1% outlier channels x20, near-cancellation}, both layers reported separately.

Run directly for the tables:  python -m tests.acceptance [n_trials]
Per (op, emulation, trial) we record: certified verdict, statistical verdict, moment verdicts under the uniform and the
worst model, max(|o - v| / B), Z under both models, flipped units vs budget.
"""
import math
import os
import statistics
import sys
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

import numoracle.shadow as no
from numoracle import formats as fm
from numoracle import refs as R
from numoracle.check import check, check_max, check_moment, check_quantized
from tests.emulations import (BF16, KINDS, attn_emul, chunked_mm, chunked_sum, fp8_quant, gelu_liger, gen, geglu_bwd_liger,
                              mxfp4, nvfp4, q8, rmsq, rn, rz_bf16, swiglu_bwd_liger)

S_ = no.shadow


# ---------------------------------------------------------------------------- case builders
# each returns a list of (op, S, {variant: (kind, output, required)}) ; kind in correct / bug / info

def _gemm(sd, kind):
    A = gen(kind, (16, 512), sd).to(BF16)
    Bm = (gen("gauss", (512, 64), sd + 1) * 0.02)
    if kind == "cancel":
        Bm[1::2] = Bm[0::2]
    Bm = Bm.to(BF16)
    S = R.gemm(S_(A), S_(Bm))
    acc = A.float() @ Bm.float()
    var = {"fp32 acc (torch)": ("correct", acc.to(BF16), False),
           "fp32 acc, chunked K (64)": ("correct", chunked_mm(A.float(), Bm.float(), 64).to(BF16), False),
           "BUG truncating output cast": ("bug", rz_bf16(acc), True)}
    c = torch.zeros_like(acc).to(BF16)
    for ch in torch.arange(512).chunk(8):
        c = (c.float() + (A[:, ch].float() @ Bm[ch].float()).to(BF16).float()).to(BF16)
    var["BUG bf16 accumulation (8 chunks)"] = ("bug", c, False)
    out = [("gemm", S, var)]
    s = (0.5 + 1.5 * torch.rand(64, generator=torch.Generator().manual_seed(sd))).float()
    Ss = R.scaled_gemm(S_(A), S_(Bm), S_(s))
    out.append(("gemm_colscale", Ss, {"fp32 scale apply": ("correct", (acc * s).to(BF16), False),
                                      "fp32 scale apply, chunked K": ("correct", (chunked_mm(A.float(), Bm.float(), 64) * s).to(BF16), False),
                                      "BUG scale applied in bf16 (tokenspeed)": ("bug", rn(rn(acc, BF16) * rn(s, BF16), BF16), True)}))
    return out


def _fp8(sd, kind):
    A = gen(kind, (16, 512), sd)
    W = gen("gauss", (64, 512), sd + 1, 0.02)
    if kind == "cancel":
        W[:, 1::2] = W[:, 0::2]
    out = []
    for gran in ("tensor", "row"):
        A8, sa = fp8_quant(A, gran)
        W8, sb = fp8_quant(W, gran)
        sbT = sb if gran == "tensor" else sb.T
        acc = A8 @ W8.T
        a16 = torch.zeros_like(acc).half()
        for c in range(0, 512, 128):
            a16 = (a16.float() + ((A8[:, c:c + 128] @ W8[:, c:c + 128].T) * sa * sbT).half().float()).half()
        var = {"fp32 acc, scales after": ("correct", ((acc * sa) * sbT).to(BF16), False),
               "chunked K (128)": ("correct", ((chunked_mm(A8, W8.T, 128) * sa) * sbT).to(BF16), False),
               "BUG scales applied in bf16 (tokenspeed)": ("bug", rn(rn(acc, BF16) * rn(sa * sbT, BF16), BF16), True),
               "BUG fp16 accumulator across 128-wide tiles": ("bug", a16.to(BF16), True)}
        out.append((f"fp8_gemm_{gran} (parity)", R.scaled_gemm_fp8(S_(A8 * sa), S_(W8 * sb), gran, quantize=False), var))
        accv = {k: (("info" if v[0] == "bug" else v[0]), v[1], False) for k, v in var.items()}
        out.append((f"fp8_gemm_{gran} (accuracy)", R.scaled_gemm_fp8(S_(A), S_(W), gran, quantize=True), accv))
    return out


def _fp4(sd, kind):
    A = gen(kind, (16, 256), sd)
    W = gen("t3" if kind == "t3" else "gauss", (64, 256), sd + 1, 0.02)
    Ah, Wh = nvfp4(A), nvfp4(W)
    out = [("nvfp4_gemm (accuracy)", R.nvfp4_gemm(S_(A), S_(W)),
            {"fp32 acc": ("correct", (Ah @ Wh.T).to(BF16), False),
             "chunked K (64)": ("correct", chunked_mm(Ah, Wh.T, 64).to(BF16), False),
             "BUG E2M1 rounding truncates": ("bug", (nvfp4(A, mode="trunc") @ Wh.T).to(BF16), False),
             "BUG block size 32": ("bug", (nvfp4(A, block=32) @ Wh.T).to(BF16), False)})]
    Ah, Wh = mxfp4(A), mxfp4(W)
    out.append(("mxfp4_gemm (accuracy)", R.mxfp4_gemm(S_(A), S_(W)),
                {"fp32 acc": ("correct", (Ah @ Wh.T).to(BF16), False),
                 "chunked K (64)": ("correct", chunked_mm(Ah, Wh.T, 64).to(BF16), False),
                 "BUG E2M1 rounding truncates": ("bug", (mxfp4(A, mode="trunc") @ Wh.T).to(BF16), False)}))
    return out


def _norms(sd, kind):
    x = gen(kind, (128, 1024), sd).to(BF16)
    w = (1 + 0.1 * gen("gauss", (1024,), sd + 3)).to(BF16)
    b = (0.1 * gen("gauss", (1024,), sd + 4)).to(BF16)
    xf, wf = x.float(), w.float()
    ms, ms2 = xf.pow(2).mean(-1, keepdim=True), chunked_sum(xf * xf, -1, 128) / 1024
    y32 = xf * torch.rsqrt(ms + 1e-6) * wf
    vb = torch.zeros(128, 1, dtype=BF16)
    for p in (xf * xf).split(128, -1):
        vb = (vb.float() + p.sum(-1, keepdim=True).to(BF16).float()).to(BF16)
    out = [("rmsnorm", R.rmsnorm(S_(x), S_(w)),
            {"fp32 (torch mean)": ("correct", y32.to(BF16), False),
             "fp32, chunked sum (128)": ("correct", (xf * torch.rsqrt(ms2 + 1e-6) * wf).to(BF16), False),
             "BUG bf16 accumulator for sum of squares": ("bug", (xf * torch.rsqrt(vb.float() / 1024 + 1e-6) * wf).to(BF16), False),
             "BUG eps added after rsqrt": ("bug", (xf * (torch.rsqrt(ms) + 1e-6) * wf).to(BF16), False),
             "BUG truncating output cast": ("bug", rz_bf16(y32), False)})]
    mu, mu2 = xf.mean(-1, keepdim=True), chunked_sum(xf, -1, 128) / 1024
    d, d2 = xf - mu, xf - mu2
    var, var2 = (d * d).mean(-1, keepdim=True), chunked_sum(d2 * d2, -1, 128) / 1024
    yl = d * torch.rsqrt(var + 1e-5) * wf + b.float()
    out.append(("layernorm", R.layernorm(S_(x), S_(w), S_(b)),
                {"two-pass fp32": ("correct", yl.to(BF16), False),
                 "two-pass fp32, chunked sums": ("correct", (d2 * torch.rsqrt(var2 + 1e-5) * wf + b.float()).to(BF16), False),
                 "torch F.layer_norm (fp32)": ("correct", F.layer_norm(xf, (1024,), wf, b.float(), 1e-5).to(BF16), False),
                 "BUG truncating output cast": ("bug", rz_bf16(yl), False)}))
    return out


def _softmax(sd, kind):
    x = (gen(kind, (64, 512), sd) * 2).to(BF16)
    xf = x.float()
    m = xf.amax(-1, keepdim=True)
    e = torch.exp(xf - m)
    l = torch.zeros_like(m).to(BF16)
    for c in e.split(64, -1):
        l = (l.float() + c.sum(-1, keepdim=True).to(BF16).float()).to(BF16)
    p = torch.softmax(xf, -1)
    return [("softmax", R.softmax(S_(x)),
             {"torch fp32": ("correct", p.to(BF16), False),
              "explicit, chunked denominator (64)": ("correct", (e / chunked_sum(e, -1, 64)).to(BF16), False),
              "BUG bf16 softmax denominator": ("bug", (e / l.float()).to(BF16), True),
              "BUG truncating output cast": ("bug", rz_bf16(p), False)})]


def _attention(sd, kind):
    q = gen(kind, (1, 2, 128, 80), sd).to(BF16)
    k = gen("gauss", (1, 2, 128, 80), sd + 1).to(BF16)
    v = gen("gauss", (1, 2, 128, 80), sd + 2).to(BF16)
    if kind == "t3":
        q = (q.float() * 3).to(BF16)                                  # peaky attention
    sc = float(torch.tensor(1 / math.sqrt(80)).float())               # the fp32 scale the kernel multiplies by
    S = R.attention(S_(q), S_(k), S_(v), sc)
    return [("attention", S,
             {"flash numerics (P bf16)": ("correct", attn_emul(q, k, v, sc), False),
              "flash numerics, chunked sums (32)": ("correct", attn_emul(q, k, v, sc, chunk=32), False),
              "BUG P stored as fp8": ("bug", attn_emul(q, k, v, sc, P="e4m3"), True),
              "BUG bf16 softmax denominator": ("bug", attn_emul(q, k, v, sc, denom="bf16"), True),
              "BUG softmax scale rounded to bf16": ("bug", attn_emul(q, k, v, float(torch.tensor(sc).to(BF16))), False),
              "BUG causal mask off by one": ("bug", attn_emul(q, k, v, sc, mask_shift=1), False)})]


def _act(sd, kind):
    a = gen(kind, (64, 512), sd).to(BF16)
    b = gen("gauss", (64, 512), sd + 1).to(BF16)
    g = gen("gauss", (64, 512), sd + 2).to(BF16)
    af, bf, gf = a.float(), b.float(), g.float()
    out = []
    y = gelu_liger(af)[0] * bf
    out.append(("geglu_tanh fwd", R.geglu_tanh(S_(a), S_(b)),
                {"Liger formula fp32": ("correct", y.to(BF16), False),
                 "torch F.gelu(tanh) fp32": ("correct", (F.gelu(af, approximate="tanh") * bf).to(BF16), False),
                 "BUG truncating output cast": ("bug", rz_bf16(y), False)}))
    Sda, Sdb = R.geglu_tanh_bwd(S_(a), S_(b), S_(g))
    da, db = geglu_bwd_liger(af, bf, gf)
    afr = af.clone().requires_grad_(True)
    (F.gelu(afr, approximate="tanh") * bf * gf).sum().backward()
    out.append(("geglu_tanh bwd (da)", Sda, {"Liger formula fp32": ("correct", da.to(BF16), False),
                                             "torch autograd fp32": ("correct", afr.grad.to(BF16), False),
                                             "BUG truncating output cast": ("bug", rz_bf16(da), False)}))
    out.append(("geglu_tanh bwd (db)", Sdb, {"Liger formula fp32": ("correct", db.to(BF16), False)}))
    ys = F.silu(af) * bf
    out.append(("swiglu fwd", R.swiglu(S_(a), S_(b)),
                {"torch F.silu fp32": ("correct", ys.to(BF16), False),
                 "a*sigmoid(a) fp32": ("correct", (af * torch.sigmoid(af) * bf).to(BF16), False),
                 "BUG truncating output cast": ("bug", rz_bf16(ys), False)}))
    Sda, Sdb = R.swiglu_bwd(S_(a), S_(b), S_(g))
    da, db = swiglu_bwd_liger(af, bf, gf)
    afr = af.clone().requires_grad_(True)
    (F.silu(afr) * bf * gf).sum().backward()
    out.append(("swiglu bwd (da)", Sda, {"Liger formula fp32": ("correct", da.to(BF16), False),
                                         "torch autograd fp32": ("correct", afr.grad.to(BF16), False)}))
    out.append(("swiglu bwd (db)", Sdb, {"Liger formula fp32": ("correct", db.to(BF16), False)}))
    return out


def _xent(sd, kind):
    x = (gen(kind, (128, 1024), sd) * 2).to(BF16)
    t = torch.randint(0, 1024, (128,), generator=torch.Generator().manual_seed(sd))
    xf = x.float()
    m = xf.amax(-1, keepdim=True)
    lse = m.squeeze(-1) + torch.log(chunked_sum(torch.exp(xf - m), -1, 128).squeeze(-1))
    lse_b = m.squeeze(-1) + torch.log(torch.exp(xf - m).sum(-1).to(BF16).float())
    xt = xf.gather(-1, t.view(-1, 1)).squeeze(-1)
    return [("cross_entropy", R.cross_entropy(S_(x), t),
             {"torch F.cross_entropy fp32": ("correct", F.cross_entropy(xf, t, reduction="none"), False),
              "logsumexp, chunked sum (128)": ("correct", lse - xt, False),
              "BUG sum(exp) rounded to bf16": ("bug", lse_b - xt, False)})]


def _rope(sd, kind):
    x = gen(kind, (128, 128), sd).to(BF16)
    pos = torch.arange(128).float()[:, None]
    inv = 1.0 / (10000 ** (torch.arange(0, 128, 2).float() / 128))
    ang = torch.cat([pos * inv, pos * inv], -1)
    cos, sin = ang.cos(), ang.sin()
    xf = x.float()
    rot = torch.cat([-xf[:, 64:], xf[:, :64]], -1)
    y = xf * cos + rot * sin
    return [("rope", R.rope(S_(x), S_(cos), S_(sin)),
             {"x*cos + rot*sin fp32": ("correct", y.to(BF16), False),
              "addcmul order": ("correct", torch.addcmul(rot * sin, xf, cos).to(BF16), False),
              "BUG truncating output cast": ("bug", rz_bf16(y), False)})]


def _rmsq(sd, kind):
    x = gen(kind, (128, 1024), sd).to(BF16)
    w = (1 + 0.1 * gen("gauss", (1024,), sd + 7)).to(BF16)
    ref = R.rmsnorm_fp8_quant(S_(x), S_(w))
    var = {"different reduction order (128 chunks)": ("correct", dict(order="kernel"), False),
           "torch mean order": ("correct", dict(order="ref"), False),
           "BUG bf16 accumulator for sum of squares": ("bug", dict(order="kernel", acc="bf16"), False),
           "BUG scale from whole batch, not per token": ("bug", dict(order="kernel", scale="batch"), False),
           "BUG eps added after rsqrt": ("bug", dict(order="kernel", eps_after=True), False)}
    outs = {}
    for name, (k, kw, req) in var.items():
        qk, sk, _ = rmsq(x, w, **kw)
        outs[name] = (k, (qk, sk), req)
    return [("rmsnorm_fp8_quant", ref, outs)]


SINGLE = {"gemm", "gemm_colscale", "fp8_gemm_tensor (parity)", "fp8_gemm_row (parity)", "fp8_gemm_tensor (accuracy)",
          "fp8_gemm_row (accuracy)", "nvfp4_gemm (accuracy)", "mxfp4_gemm (accuracy)", "rope"}
BUILDERS = [_gemm, _fp8, _fp4, _norms, _rmsq, _softmax, _attention, _act, _xent, _rope]


# ---------------------------------------------------------------------------- evaluation
def _eval(op, S, out):
    if op == "rmsnorm_fp8_quant":
        (qk, sk) = out
        rep = check_quantized(qk, sk, S["codes"], S["scales"], S["z"], "e4m3", "row")
        st = rep["statistical"]["details"]["checks"][0]["details"]
        deq = check_max((qk * sk).double(), S["deq"])
        return dict(cert=rep["certified"]["verdict"], stat=rep["statistical"]["verdict"], mom_u=None, mom_w=None,
                    ratio=deq["details"]["max_ratio"], Zu=None, Zw=None, flips=st["flipped_units"], budget=st["budget"],
                    deq_cert=deq["verdict"], model=None, tie=None, DB=_dshare(S["deq"]))
    o = out.double()
    rep = check(o, S)
    mu, mw = check_moment(o, S, model="uniform"), check_moment(o, S, model="worst")
    stat = rep["statistical"]["details"]["checks"]
    fl = [c for c in stat if c["check"] == "check_flips"]
    return dict(cert=rep["certified"]["verdict"], stat=rep["statistical"]["verdict"], mom_u=mu["verdict"], mom_w=mw["verdict"],
                ratio=rep["ratio"], Zu=mu["details"]["Z"], Zw=mw["details"]["Z"],
                flips=fl[0]["details"]["flipped_units"] if fl else None, budget=fl[0]["details"]["budget"] if fl else None,
                model=stat[0]["details"]["model"], tie=stat[0]["details"]["tie_fraction"], neff=stat[0]["details"]["neff"],
                DB=_dshare(S))


def _dshare(S):
    """Median over elements of D / B (share of the certified bound that comes from D)."""
    B = S.bound()
    ok = torch.isfinite(B) & (B > 0)
    return float((S.D[ok] / B[ok]).median()) if bool(ok.any()) else None


def run(n_trials=200, verbose=True, builders=None):
    recs = defaultdict(list)               # (op, variant) -> list of dicts
    kinds = {}
    t0 = time.time()
    for b in builders or BUILDERS:
        tb = time.time()
        for t in range(n_trials):
            dk = KINDS[t % len(KINDS)]
            seed = 10_000 + 97 * t
            # Student-t's Chi2 sampler uses the global RNG, unlike gen's local
            # generator. Match T7/T10's protocol without changing caller state.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                cases = b(seed, dk)
            for op, S, var in cases:
                for vname, (kind, out, req) in var.items():
                    r = _eval(op, S, out)
                    r.update(kind=kind, required=req, data=dk, seed=seed, trial=t)
                    recs[(op, vname)].append(r)
                    kinds[(op, vname)] = (kind, req)
        if verbose:
            print(f"  [{b.__name__[1:]}: {n_trials} trials in {time.time() - tb:.0f}s]", flush=True)
    if verbose:
        print(f"  [total {time.time() - t0:.0f}s]")
    return recs


def _med(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return statistics.median(xs) if xs else None


def _fmt(x, f="{:.3g}"):
    return "-" if x is None else f.format(x)


def summarize(recs):
    ops = list(dict.fromkeys(op for op, _ in recs))
    res = {}
    print("\n=== Soundness (false alarms on CORRECT emulations), per layer ===")
    print(f"{'op':28s}{'correct emulation':42s}{'n':>5s}{'cert FA':>9s}{'cert inc':>9s}{'stat FA':>9s}{'stat inc':>9s}"
          f"{'mom-unif FA':>12s}{'mom-worst FA':>13s}{'auto model':>11s}")
    for op in ops:
        for (o, vn), rs in recs.items():
            if o != op or rs[0]["kind"] != "correct":
                continue
            n = len(rs)
            cf = sum(r["cert"] == "fail" for r in rs)
            ci = sum(r["cert"] == "inconclusive" for r in rs)
            sf = sum(r["stat"] == "fail" for r in rs)
            si = sum(r["stat"] == "inconclusive" for r in rs)
            mu = sum(r["mom_u"] in ("fail", "assumption_violation") for r in rs) if rs[0]["mom_u"] else None
            mw = sum(r["mom_w"] in ("fail", "assumption_violation") for r in rs) if rs[0]["mom_w"] else None
            models = sorted({r["model"] for r in rs if r["model"]})
            print(f"{op[:27]:28s}{vn[:41]:42s}{n:5d}{cf:6d}/{n:<2d}{ci:6d}/{n:<2d}{sf:6d}/{n:<2d}{si:6d}/{n:<2d}"
                  f"{_fmt(mu, '{:d}'):>12s}{_fmt(mw, '{:d}'):>13s}{','.join(models) or '-':>11s}")
            res.setdefault(op, {}).setdefault("sound", []).append(dict(variant=vn, n=n, cert_fa=cf, cert_inc=ci, stat_fa=sf, stat_inc=si,
                                                                         mom_u_fa=mu, mom_w_fa=mw))
    print("\n=== Tightness: median over correct trials of max(|o - v| / B)  (need >= 0.1 single op, >= 0.03 composite) ===")
    print(f"{'op':28s}{'type':>10s}{'median ratio':>14s}{'min':>8s}{'max':>8s}{'need':>7s}{'ok':>5s}")
    for op in ops:
        rs = [r for (o, vn), rr in recs.items() if o == op for r in rr if r["kind"] == "correct"]
        med = _med([r["ratio"] for r in rs])
        need = 0.1 if op in SINGLE else 0.03
        ok = med is not None and med >= need
        print(f"{op[:27]:28s}{'single' if op in SINGLE else 'composite':>10s}{med:14.3f}{min(r['ratio'] for r in rs):8.3f}"
              f"{max(r['ratio'] for r in rs):8.3f}{need:7.2f}{'yes' if ok else 'NO':>5s}")
        res.setdefault(op, {})["tight"] = dict(median_ratio=med, need=need, ok=ok)
    print("\n=== Sensitivity: detection rate of seeded bugs (fail verdicts), per layer ===")
    print(f"{'op':28s}{'bug':46s}{'req':>4s}{'cert':>7s}{'stat':>7s}{'either':>8s}{'either*':>8s}{'mom-unif':>9s}{'mom-worst':>10s}")
    print("   (either* = either layer, on the data kinds oracle.py used: gauss, t3, outlier; near-cancellation excluded)")
    for op in ops:
        for (o, vn), rs in recs.items():
            if o != op or rs[0]["kind"] not in ("bug", "info"):
                continue
            n = len(rs)
            c = sum(r["cert"] == "fail" for r in rs) / n
            s = sum(r["stat"] == "fail" for r in rs) / n
            e = sum(r["cert"] == "fail" or r["stat"] == "fail" for r in rs) / n
            mu = sum(r["mom_u"] == "fail" for r in rs) / n if rs[0]["mom_u"] else None
            mw = sum(r["mom_w"] == "fail" for r in rs) / n if rs[0]["mom_w"] else None
            ro = [r for r in rs if r["data"] != "cancel"]
            eo = sum(r["cert"] == "fail" or r["stat"] == "fail" for r in ro) / max(1, len(ro))
            req = "yes" if rs[0]["required"] else ""
            print(f"{op[:27]:28s}{vn[:45]:46s}{req:>4s}{c:7.0%}{s:7.0%}{e:8.0%}{eo:8.0%}{_fmt(mu, '{:.0%}'):>9s}{_fmt(mw, '{:.0%}'):>10s}")
            res.setdefault(op, {}).setdefault("sens", []).append(dict(variant=vn, kind=rs[0]["kind"], required=rs[0]["required"],
                                                                        cert=c, stat=s, either=e, mom_u=mu, mom_w=mw))
    print("\n=== Per-op summary (correct emulations): median max(|o-v|/B), median Z per model, flips vs budget, median D/B ===")
    print(f"{'reference op':28s}{'med ratio':>10s}{'med Z unif':>11s}{'med Z worst':>12s}{'flipped units (med)':>20s}{'budget (med)':>13s}"
          f"{'max flips/budget':>17s}{'med D/B':>9s}")
    for op in ops:
        rs = [r for (o, vn), rr in recs.items() if o == op for r in rr if r["kind"] == "correct"]
        fl = [r for r in rs if r["flips"] is not None]
        mx = max((r["flips"] / r["budget"] for r in fl), default=None)
        print(f"{op[:27]:28s}{_med([r['ratio'] for r in rs]):10.3f}{_fmt(_med([r['Zu'] for r in rs])):>11s}"
              f"{_fmt(_med([r['Zw'] for r in rs])):>12s}{_fmt(_med([r['flips'] for r in fl]), '{:.0f}'):>20s}"
              f"{_fmt(_med([r['budget'] for r in fl]), '{:.1f}'):>13s}{_fmt(mx, '{:.3f}'):>17s}"
              f"{_fmt(_med([r.get('DB') for r in rs]), '{:.3f}'):>9s}")
        res.setdefault(op, {})["summary"] = dict(med_ratio=_med([r["ratio"] for r in rs]), Zu=_med([r["Zu"] for r in rs]),
                                                 Zw=_med([r["Zw"] for r in rs]))
    compare_baseline(res)
    return res


BASELINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "cpu_tests_addendum3.txt")


def _parse_baseline(path):
    tight, sens, sec = {}, {}, None
    for line in open(path):
        if line.startswith("=== Tightness"):
            sec = "t"
        elif line.startswith("=== Sensitivity"):
            sec = "s"
        elif line.startswith("==="):
            sec = None
        elif sec == "t" and len(line) > 40 and line[28:38].strip() in ("single", "composite"):
            tight[line[:28].strip()] = float(line[38:52])
        elif sec == "s" and line.startswith(("gemm", "fp8", "nvfp4", "mxfp4", "rms", "layer", "soft", "atten", "geglu",
                                             "swiglu", "cross", "rope")):
            pct = [float(x.rstrip("%")) / 100 for x in line[74:].split() if x.endswith("%")]
            if len(pct) >= 3:
                sens[(line[:28].strip(), line[28:74].strip())] = pct[2]
    return tight, sens


def compare_baseline(res, path=BASELINE):
    """Addendum 4 section 8: report every tightness or sensitivity number that drops by more than 10%."""
    if not os.path.exists(path):
        return
    tight, sens = _parse_baseline(path)
    print("\n=== Changes vs the Addendum 3 run (results/cpu_tests_addendum3.txt): drops > 10% ===")
    drops = []
    for op, r in res.items():
        old = tight.get(op)
        new = r.get("tight", {}).get("median_ratio")
        if old and new is not None and new < 0.9 * old:
            drops.append(f"   tightness {op}: {old:.3f} -> {new:.3f}")
        for sv in r.get("sens", []):
            o = sens.get((op[:27], sv["variant"][:45]))
            if o is not None and sv["either"] < o - 0.10:
                drops.append(f"   sensitivity {op} / {sv['variant']}: {o:.0%} -> {sv['either']:.0%}")
    print("\n".join(drops) if drops else "   none")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    print(f"torch {torch.__version__}, CPU, {n} trials per op over data kinds {KINDS}")
    summarize(run(n))
