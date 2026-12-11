"""Liger-Kernel subjects (Task 2a): inputs, kernel calls, torch references, numoracle references, library tolerances.

Configuration of every subject (fixed, recorded in summary.md): rms_norm casting_mode="llama", offset 0, affine;
layer_norm affine; swiglu/geglu plain (gate_multiplier 1); cross_entropy reduction="mean" or "none", no weight / softcap /
label smoothing / z-loss / ignored targets (gradient computed in the forward pass, grad_output = 1); rope full rotary
dim with cos/sin in the input dtype (as HuggingFace builds them).

The numoracle references follow the Triton code operation by operation. Profiles (Addendum 4 section 5): tl.* math
(tl.sigmoid, tl.exp2, tl.log, fp32 "/") uses "triton_fast"; libdevice rsqrt / tanh use "accurate". bf16/fp16 * bf16/fp16
in Triton is one RN rounding to that dtype; stores round to the pointer's dtype.
"""
import math
import os
import re

import torch
import torch.nn.functional as F

import numoracle.shadow as no
from numoracle import formats as fm

F64 = torch.float64
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
KINDS = ("gauss", "t3", "outlier")
FAST, ACC = "triton_fast", "accurate"
SHAPES = {
    "rms_norm": [(64, 1024), (37, 1000), (16, 4096), (13, 3000)],
    "layer_norm": [(64, 1024), (37, 1000), (16, 4096), (13, 3000)],
    "swiglu": [(64, 1024), (37, 1000), (16, 4096), (13, 3000)],
    "geglu": [(64, 1024), (37, 1000), (16, 4096), (13, 3000)],
    "cross_entropy": [(32, 4096), (17, 1000), (8, 32000), (5, 12345)],
    "rope": [(2, 64, 8, 2, 64), (1, 37, 4, 4, 128), (2, 128, 16, 4, 128), (1, 50, 12, 4, 96)],
}
EPS_RMS, EPS_LN = 1e-6, 1e-6
f32 = lambda x: float(torch.tensor(x, dtype=torch.float32))         # Python float literal as Triton's fp32 constant


# ---------------------------------------------------------------------------- data
def gen(kind, shape, seed, device, std=1.0):
    """{gaussian, student-t(3), 1% outlier channels x20} on the last axis."""
    g = torch.Generator().manual_seed(seed)
    if kind == "gauss":
        x = torch.randn(*shape, generator=g)
    elif kind == "t3":
        z = torch.randn(*shape, generator=g)
        c = torch.randn(3, *shape, generator=g).pow(2).sum(0)      # chi2(3) from the seeded generator (reproducible)
        x = z / torch.sqrt(c / 3) / math.sqrt(3.0)
    else:
        x = torch.randn(*shape, generator=g)
        ch = torch.rand(shape[-1], generator=g) < 0.01
        x[..., ch] *= 20.0
    return (x * std).to(device)


def degen_rows(shape, seed, eps, center, device):
    """'Degenerate rows' (Item 2 of the 2a review): every row has mean square (rms_norm) or variance (layer_norm, rows
    centred) equal to eps * f, f log-uniform in [1/4, 4], so eps is not negligible next to the row statistic."""
    g = torch.Generator().manual_seed(seed)
    R, H = shape
    z = torch.randn(R, H, generator=g, dtype=F64)
    if center:
        z = z - z.mean(-1, keepdim=True)
    f = torch.exp(torch.empty(R, 1, dtype=F64).uniform_(math.log(0.25), math.log(4.0), generator=g))
    x = z / z.pow(2).mean(-1, keepdim=True).sqrt() * (eps * f).sqrt()
    return x.float().to(device)


def make_inputs(op, shape, dt, seed, kind, device):
    t = DTYPES[dt]
    G = lambda shp, s, std=1.0, k=kind: gen(k, shp, seed * 101 + s, device, std).to(t)
    if op in ("rms_norm", "layer_norm"):
        R, H = shape
        if kind == "degen":
            X = degen_rows((R, H), seed * 101, EPS_RMS if op == "rms_norm" else EPS_LN, op == "layer_norm", device).to(t)
        else:
            X = G((R, H), 0)
        d = dict(X=X, W=(1 + 0.1 * gen("gauss", (H,), seed * 101 + 1, device)).to(t), dY=G((R, H), 2, k="gauss"))
        if op == "layer_norm":
            d["B"] = (0.1 * gen("gauss", (H,), seed * 101 + 3, device)).to(t)
        return d
    if op in ("swiglu", "geglu"):
        R, H = shape
        return dict(a=G((R, H), 0), b=G((R, H), 1, k="gauss"), dc=G((R, H), 2, k="gauss"))
    if op == "cross_entropy":
        BT, V = shape
        g = torch.Generator().manual_seed(seed * 101 + 5)
        return dict(X=G((BT, V), 0), target=torch.randint(0, V, (BT,), generator=g).to(device))
    if op == "rope":
        bsz, sl, nqh, nkh, hd = shape
        pos = torch.arange(sl, dtype=torch.float32, device=device)[:, None]
        inv = 1.0 / (10000 ** (torch.arange(0, hd, 2, dtype=torch.float32, device=device) / hd))
        ang = torch.cat([pos * inv, pos * inv], -1)[None]                 # (1, sl, hd)
        return dict(q=G((bsz, nqh, sl, hd), 0), k=G((bsz, nkh, sl, hd), 1), cos=ang.cos().to(t), sin=ang.sin().to(t),
                    dq=G((bsz, nqh, sl, hd), 2, k="gauss"), dk=G((bsz, nkh, sl, hd), 3, k="gauss"))
    raise ValueError(op)


def reduction_length(op, shape):
    return {"rms_norm": shape[-1], "layer_norm": shape[-1], "cross_entropy": shape[-1]}.get(op, 1)


# ---------------------------------------------------------------------------- kernel calls
def run_kernel(mod, op, inp, scalar=lambda x: x, clone_inputs=True):
    """Forward then backward with the (possibly mutated) module. Returns {output name: tensor}."""
    c = (lambda t: t.clone()) if clone_inputs else (lambda t: t)
    if op == "rms_norm":
        Y, X, RSTD, BS, nw, cm = mod.rms_norm_forward(c(inp["X"]), inp["W"], scalar(EPS_RMS), scalar(0.0), "llama", None)
        dX, dW = mod.rms_norm_backward(c(inp["dY"]), X, inp["W"], RSTD, scalar(0.0), cm, BS, nw, False, None)
        return dict(Y=Y, dX=dX, dW=dW)
    if op == "layer_norm":
        Y, X, Mean, RSTD, BS, nw = mod.layer_norm_forward(c(inp["X"]), inp["W"], inp["B"], scalar(EPS_LN))
        dX, dW, dB = mod.layer_norm_backward(c(inp["dY"]), X, inp["W"], inp["B"], Mean, RSTD)
        return dict(Y=Y, dX=dX, dW=dW, dB=dB)
    if op == "swiglu":
        _, _, cc = mod.swiglu_forward(c(inp["a"]), c(inp["b"]))
        da, db = mod.swiglu_backward(c(inp["a"]), c(inp["b"]), c(inp["dc"]))
        return dict(c=cc, da=da, db=db)
    if op == "geglu":
        _, _, cc = mod.geglu_forward(c(inp["a"]), c(inp["b"]))
        da, db = mod.geglu_backward(c(inp["a"]), c(inp["b"]), c(inp["dc"]))
        return dict(c=cc, da=da, db=db)
    if op == "cross_entropy":
        x = c(inp["X"]).requires_grad_(True)
        reduction = inp.get("reduction", "mean")
        with torch.no_grad():
            loss, _, _, _, grad = mod.cross_entropy_forward(x, inp["target"], None, -100, 0.0, 0.0, reduction, None, False)
        return dict(loss=loss.detach().reshape(-1), grad=grad.detach())
    if op == "rope":
        q, k = mod.rope_forward(c(inp["q"]), c(inp["k"]), inp["cos"], inp["sin"])[:2]
        dq, dk = mod.rope_backward(c(inp["dq"]), c(inp["dk"]), inp["cos"], inp["sin"])
        return dict(q=q, k=k, dq=dq, dk=dk)
    raise ValueError(op)


# ---------------------------------------------------------------------------- torch references (same dtype)
def torch_ref(op, inp):
    """HuggingFace-style torch implementations in the input dtype (what the library's own tests compare against)."""
    if op == "rms_norm":
        X = inp["X"].clone().requires_grad_(True)
        W = inp["W"].clone().requires_grad_(True)
        h = X.to(torch.float32)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS_RMS)
        Y = W * h.to(X.dtype)
        Y.backward(inp["dY"])
        return dict(Y=Y.detach(), dX=X.grad, dW=W.grad)
    if op == "layer_norm":
        X, W, B = (inp[k].clone().requires_grad_(True) for k in ("X", "W", "B"))
        Y = F.layer_norm(X, (X.shape[-1],), W, B, EPS_LN)
        Y.backward(inp["dY"])
        return dict(Y=Y.detach(), dX=X.grad, dW=W.grad, dB=B.grad)
    if op in ("swiglu", "geglu"):
        a, b = (inp[k].clone().requires_grad_(True) for k in ("a", "b"))
        act = F.silu(a) if op == "swiglu" else F.gelu(a, approximate="tanh")
        y = act * b
        y.backward(inp["dc"])
        return dict(c=y.detach(), da=a.grad, db=b.grad)
    if op == "cross_entropy":
        X = inp["X"].clone().requires_grad_(True)
        loss = F.cross_entropy(X, inp["target"], reduction=inp.get("reduction", "mean"))
        loss.backward(torch.ones_like(loss))
        return dict(loss=loss.detach().reshape(-1), grad=X.grad)
    if op == "rope":
        q, k = (inp[n].clone().requires_grad_(True) for n in ("q", "k"))
        cos, sin = inp["cos"][:, None], inp["sin"][:, None]
        rot = lambda x: torch.cat([-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]], -1)
        qo, ko = q * cos + rot(q) * sin, k * cos + rot(k) * sin
        torch.autograd.backward([qo, ko], [inp["dq"], inp["dk"]])
        return dict(q=qo.detach(), k=ko.detach(), dq=q.grad, dk=k.grad)
    raise ValueError(op)


# ---------------------------------------------------------------------------- numoracle references (Liger numerics)
def _fmt(t):
    return {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}[t]


def _mul_dt(a, b, dt):
    """Triton a * b: fp32 if either operand is fp32 (then the store rounds), else one rounding to the low dtype."""
    return no.mul(a, b, out=dt)


def ref_rms_norm(inp):
    X, W, dY = inp["X"], inp["W"], inp["dY"]
    dt = _fmt(X.dtype)
    n = X.shape[-1]
    x, w, dy = no.shadow(X), no.shadow(W), no.shadow(dY)
    ms = no.div(no.sum(no.mul(x, x, "fp32"), -1, keepdim=True, acc="fp32", out=None), float(n), "fp32", lib=FAST)
    r = no.rsqrt(no.add(ms, f32(EPS_RMS), "fp32"), "fp32", lib=ACC)                   # libdevice rsqrt
    xn = no.cast(no.mul(x, r, "fp32"), dt)                                            # X_row.to(X_row_dtype)
    Y = no.mul(xn, w, out=dt)                                                         # (offset + W) in fp32, store
    # backward (casting_mode llama)
    m = no.mul(dy, w, "fp32")
    t1 = no.mul(r, m, "fp32")
    inv_n = no.div(no.const(1.0), no.const(float(n)), "fp32", lib=FAST)
    s = no.sum(no.mul(m, x, "fp32"), -1, keepdim=True, acc="fp32", out=None)
    a = no.mul(no.mul(no.mul(no.mul(no.mul(inv_n, -1.0, out=None), r, "fp32"), r, "fp32"), s, "fp32"), x, "fp32")
    dX = no.cast(no.add(t1, no.mul(r, a, "fp32"), "fp32"), dt)
    p = _mul_dt(dy, no.cast(no.mul(x, r, "fp32"), dt), dt)                          # dY_row * (...).to(X_dtype): both
    # operands are in the input dtype (llama mode keeps dY_row unconverted), so Triton rounds the product to that dtype
    dW = no.cast(no.sum(p, 0, acc="fp32", out=None), dt)
    return dict(Y=Y, dX=dX, dW=dW)


def ref_layer_norm(inp):
    X, W, B, dY = inp["X"], inp["W"], inp["B"], inp["dY"]
    dt = _fmt(X.dtype)
    n = float(X.shape[-1])
    x, w, b, dy = (no.shadow(inp[k]) for k in ("X", "W", "B", "dY"))
    mean = no.div(no.sum(x, -1, keepdim=True, acc="fp32", out=None), n, "fp32", lib=FAST)
    xc = no.sub(x, mean, "fp32")
    var = no.div(no.sum(no.mul(xc, xc, "fp32"), -1, keepdim=True, acc="fp32", out=None), n, "fp32", lib=FAST)
    r = no.rsqrt(no.add(var, f32(EPS_LN), "fp32"), "fp32", lib=ACC)
    Y = no.cast(no.add(no.mul(no.mul(xc, r, "fp32"), w, "fp32"), b, "fp32"), dt)
    x_hat = no.mul(no.sub(x, mean, "fp32"), r, "fp32")
    wdy = no.mul(w, dy, "fp32")
    c1 = no.div(no.sum(no.mul(x_hat, wdy, "fp32"), -1, keepdim=True, acc="fp32", out=None), n, "fp32", lib=FAST)
    c2 = no.div(no.sum(wdy, -1, keepdim=True, acc="fp32", out=None), n, "fp32", lib=FAST)
    dX = no.cast(no.mul(no.sub(wdy, no.add(no.mul(x_hat, c1, "fp32"), c2, "fp32"), "fp32"), r, "fp32"), dt)
    dW = no.cast(no.sum(no.mul(dy, x_hat, "fp32"), 0, acc="fp32", out=None), dt)
    dB = no.cast(no.sum(dy, 0, acc="fp32", out=None), dt)
    return dict(Y=Y, dX=dX, dW=dW, dB=dB)


def ref_swiglu(inp):
    dt = _fmt(inp["a"].dtype)
    a, b, dc = (no.shadow(inp[k]) for k in ("a", "b", "dc"))
    sig = no.sigmoid(a, "fp32", lib=FAST)
    silu = no.mul(a, sig, "fp32")
    c = _mul_dt(no.cast(silu, dt), b, dt)
    db = no.cast(no.mul(dc, silu, "fp32"), dt)
    t = no.add(no.mul(silu, no.sub(1.0, sig, "fp32"), "fp32"), sig, "fp32")
    da = no.cast(no.mul(no.mul(dc, t, "fp32"), b, "fp32"), dt)
    return dict(c=c, da=da, db=db)


C0, C1 = f32(0.7978845608028654), f32(0.044715)
K3 = f32(3 * 0.044715)


def _gelu_parts(a):
    a3 = no.mul(no.mul(a, a, "fp32"), a, "fp32")
    arg = no.mul(C0, no.add(a, no.mul(C1, a3, "fp32"), "fp32"), "fp32")
    t = no.tanh(arg, "fp32", lib=ACC)                                                 # libdevice tanh
    g = no.mul(no.mul(0.5, a, "fp32"), no.add(1.0, t, "fp32"), "fp32")
    return t, g


def ref_geglu(inp):
    dt = _fmt(inp["a"].dtype)
    a, b, dc = (no.shadow(inp[k]) for k in ("a", "b", "dc"))
    t, g = _gelu_parts(a)
    c = _mul_dt(no.cast(g, dt), b, dt)
    db = no.cast(no.mul(dc, no.cast(g, dt), "fp32"), dt)
    term1 = no.mul(0.5, no.add(1.0, t, "fp32"), "fp32")
    poly = no.mul(C0, no.add(1.0, no.mul(no.mul(K3, a, "fp32"), a, "fp32"), "fp32"), "fp32")
    term2 = no.mul(no.mul(no.mul(0.5, a, "fp32"), no.sub(1.0, no.mul(t, t, "fp32"), "fp32"), "fp32"), poly, "fp32")
    da = no.cast(no.mul(_mul_dt(dc, b, dt), no.add(term1, term2, "fp32"), "fp32"), dt)
    return dict(c=c, da=da, db=db)


def ref_cross_entropy(inp):
    X, target = inp["X"], inp["target"]
    dt = _fmt(X.dtype)
    BT, V = X.shape
    x = no.shadow(X)
    m = no.Shadow(x.v.amax(-1, keepdim=True))                                         # exact max of the fp32 logits
    e = no.exp(no.sub(x, m, "fp32"), "fp32", lib=FAST)                                # exp2((x - m) log2 e)
    d = no.sum(e, -1, keepdim=True, acc="fp32", out=None)
    lse = no.add(m, no.log(d, "fp32", lib=FAST), "fp32")
    xy = no.gather(x, -1, target.view(-1, 1))
    reduction = inp.get("reduction", "mean")
    if reduction not in ("mean", "none"):
        raise ValueError(reduction)
    p = no.div(e, d, "fp32", lib=FAST)
    row_loss = no.sub(lse, xy, "fp32")
    g_y = no.sub(p, 1.0, "fp32")
    if reduction == "mean":
        N = float(BT)
        loss_i = no.cast(no.div(row_loss, N, "fp32", lib=FAST), dt)
        loss = no.reshape(no.sum(no.reshape(loss_i, (BT,)), 0, acc="fp32", out=dt), (1,))
        g_other = no.cast(no.div(p, N, "fp32", lib=FAST), dt)
        g_y = no.cast(no.div(g_y, N, "fp32", lib=FAST), dt)
    else:
        # cross_entropy.py:269 and 320 skip normalization; 463 returns loss_1d directly.
        loss = no.reshape(no.cast(row_loss, dt), (BT,))
        g_other, g_y = no.cast(p, dt), no.cast(g_y, dt)
    onehot = torch.zeros(BT, V, dtype=torch.bool, device=X.device)
    onehot[torch.arange(BT, device=X.device), target] = True
    grad = no.where(onehot, g_y, g_other)
    return dict(loss=loss, grad=grad)


def ref_rope(inp):
    dt = _fmt(inp["q"].dtype)
    hd = inp["q"].shape[-1]
    h = hd // 2
    cos = no.shadow(inp["cos"][..., :h][:, None])                                     # (1, 1, sl, hd/2)
    sin = no.shadow(inp["sin"][..., :h][:, None])

    def rot(x, back):
        x = no.shadow(x)
        x1, x2 = x[..., :h], x[..., h:]
        if not back:
            y1 = no.sub(no.mul(x1, cos, dt), no.mul(x2, sin, dt), dt)
            y2 = no.add(no.mul(x2, cos, dt), no.mul(x1, sin, dt), dt)
        else:
            y1 = no.add(no.mul(x1, cos, dt), no.mul(x2, sin, dt), dt)
            y2 = no.sub(no.mul(x2, cos, dt), no.mul(x1, sin, dt), dt)
        return no.cat([y1, y2], -1)
    return dict(q=rot(inp["q"], False), k=rot(inp["k"], False), dq=rot(inp["dq"], True), dk=rot(inp["dk"], True))


REFS = dict(rms_norm=ref_rms_norm, layer_norm=ref_layer_norm, swiglu=ref_swiglu, geglu=ref_geglu,
            cross_entropy=ref_cross_entropy, rope=ref_rope)


def numoracle_ref(op, inp):
    return REFS[op](inp)


# ---------------------------------------------------------------------------- library tolerances (checked by hand)
# Liger-Kernel 91e51dfd, test/transformers/: for every op the test that compares this kernel with an independent
# reference, its (atol, rtol) per dtype with the line of the values, the reference it uses and what rtol multiplies in
# its assertion. A dtype the test does not parametrize is not tested by Liger ("Liger 未测"). Checked by hand; the
# cited lines are re-read by check_library_tolerances() (the earlier regex parser missed every test that is the first
# function of its file: layer_norm, geglu, rope).
#   ref = "torch": the reference runs in the kernel's dtype (our torch reference); "exact": the test's reference is fp32
#         computed from the same inputs (our float64 value; the difference is ~1e-7 relative, far below the tolerance)
#   rel = "ref": |o - r| <= atol + rtol |r|;  "out": |o - r| <= atol + rtol |o| (torch.allclose(reference, liger) and
#         Liger's assert_verbose_allclose(reference, liger) scale rtol by the Liger output)
LIB_TOL = {
    "rms_norm": dict(
        test="test_rms_norm.py::test_correctness (line 197)", ref="torch", rel="out",
        check="assert_verbose_allclose(ref, liger): tolerance = atol + rtol |liger| (test/utils.py:168-171)",
        outputs="Y, dW, dX (lines 227, 229, 232)", reference="HF LlamaRMSNorm in the input dtype (llama casting)",
        tol={"fp32": (1e-4, 1e-6, "161"), "bf16": (2e-1, 2e-2, "163-165")}),
    "layer_norm": dict(
        test="test_layer_norm.py::test_liger_layer_norm (line 29)", ref="torch", rel="ref",
        check="torch.allclose(liger, torch): tolerance = atol + rtol |torch|",
        outputs="Y, dX, dW, dB (lines 55, 61-63)", reference="torch.nn.LayerNorm in the input dtype",
        tol={"fp32": (1e-5, 1e-5, "25"), "bf16": (2e-2, 2e-2, "26")}),
    "swiglu": dict(
        test="test_swiglu.py::test_triton_silumul_correctness (line 846)", ref="exact", rel="ref",
        check="torch.testing.assert_close(liger.float(), fp32_ref): tolerance = atol + rtol |ref|",
        outputs="y, da, db (lines 864-866)", reference="fp32 silu(a) * b from the same inputs (_ref_silu_mul, line 93)",
        tol={"fp32": (2e-4, 1e-4, "101"), "fp16": (1e-2, 1e-2, "102"), "bf16": (1e-2, 1e-2, "102")},
        note="kernel-level test; tolerances from _silu_tol (lines 98-102), dtypes _SILU_DTYPES (lines 73-81). The "
             "MLP-level test_correctness_llamamlp (line 128; fp32 1.0/1e-5, bf16 1e4/1e-2, used before) also covers "
             "the matmuls; test_correctness_functional (line 472) compares two Liger entry points"),
    "geglu": dict(
        test="test_geglu.py::test_correctness (line 52)", ref="torch", rel="out",
        check="torch.allclose(hf_mlp, liger_mlp): tolerance = atol + rtol |liger|",
        outputs="MLP output, gate/up/down weight grads, x grad (_test_correctness_direct, lines 191-226)",
        reference="HF LlamaMLP with GELU-tanh in the input dtype",
        tol={"fp32": (1e-0, 2e-6, "41"), "bf16": (1e-2, 1e-2, "43-47")},
        note="MLP-level only: the tolerance is for a whole MLP (matmuls included), applied here to the kernel's "
             "outputs; there is no kernel-level test against a reference (test_correctness_functional, line 246, "
             "compares two Liger entry points)"),
    "cross_entropy": dict(
        test="test_cross_entropy.py::test_correctness (line 554)", ref="torch", rel="out",
        check="torch.allclose(torch_ce, liger_ce): tolerance = atol + rtol |liger|",
        outputs="loss, dX (lines 93, 97); reductions sum / mean / none (line 540)",
        reference="torch.nn.CrossEntropyLoss in the input dtype",
        tol={"bf16": (1e-8, 5e-2, "546-548"), "fp32": (1e-8, 1e-6, "551")}),
    "rope": dict(
        test="test_rope.py::test_correctness (line 54)", ref="torch", rel="out",
        check="torch.allclose(hf, liger): tolerance = atol + rtol |liger|",
        outputs="q, k, dq, dk (lines 91-92, 103-104)",
        reference="HF apply_rotary_pos_emb, cos/sin of LlamaRotaryEmbedding, input dtype",
        tol={"fp32": (1e-5, 1e-5, "40"), "bf16": (1e-1, 1e-5, "42-44"), "fp16": (1e-2, 1e-5, "47")}),
}
NOT_TESTED = "Liger 未测 (not tested by Liger)"


def library_tolerances():
    """{op: {dtype: (atol, rtol, source, ref, rel)}} for the dtypes Liger tests."""
    out = {}
    for op, d in LIB_TOL.items():
        f = d["test"].split("::")[0]
        out[op] = {dt: (a, r, f"{f}:{ln} ({d['test'].split('::')[1]})", d["ref"], d["rel"])
                   for dt, (a, r, ln) in d["tol"].items()}
    return out


def check_library_tolerances(repo_root):
    """Re-read every cited line of the pinned test files: the tolerance values must appear there. Returns problems."""
    bad = []
    names = {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}
    for op, d in LIB_TOL.items():
        f = d["test"].split("::")[0]
        lines = open(os.path.join(repo_root, "test", "transformers", f)).read().splitlines()
        for dt, (a, r, ln) in d["tol"].items():
            lo, hi = (int(x) for x in (ln.split("-") * 2)[:2])
            txt = " ".join(lines[lo - 1:hi])
            nums = [float(x) for x in re.findall(r"(?<![\w.])[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?", txt)]
            if not (any(math.isclose(x, a) for x in nums) and any(math.isclose(x, r) for x in nums)):
                bad.append(f"{op} {dt}: {a}, {r} not on {f}:{ln}: {txt.strip()[:100]}")
            ctx = " ".join(lines[max(0, lo - 4):hi])
            if f != "test_swiglu.py" and names[dt] not in ctx:
                bad.append(f"{op} {dt}: torch.{names[dt]} not next to {f}:{ln}")
    return bad


# ---------------------------------------------------------------------------- subject adapter for experiments.mutation
class Liger:
    """Task 2a subject: the six Liger-Kernel ops at the pinned commit."""
    name = "liger"
    title = "Task 2a: mutation testing of Liger-Kernel"
    kinds = KINDS
    shapes = SHAPES
    degen_ops = ("rms_norm", "layer_norm")
    config = ("rms_norm casting_mode=llama offset=0; layer_norm affine; swiglu/geglu plain; cross_entropy reduction=mean "
              "(no weight/softcap/smoothing/z-loss/ignore); rope full rotary, cos/sin in the input dtype")
    profiles = "tl.* math (sigmoid, exp2, log, fp32 '/') = triton_fast; libdevice rsqrt/tanh = accurate"

    def __init__(self, args):
        from experiments import liger_loader as LL
        self.LL = LL
        self.root = args.liger_dir
        self.src = LL.ensure_checkout(args.liger_dir)
        self.ops = list(LL.OPS)
        self.ce_reductions = tuple(getattr(args, "ce_reductions", "mean,none").split(","))
        if not self.ce_reductions or any(r not in ("mean", "none") for r in self.ce_reductions):
            raise ValueError("--ce-reductions must contain mean and/or none")
        self.config = self.config.replace("reduction=mean", "reduction=" + ",".join(self.ce_reductions))
        bad = check_library_tolerances(self.root)
        if bad:
            raise RuntimeError("library tolerance table does not match the pinned tests: " + "; ".join(bad))

    def commits(self):
        return {"Liger-Kernel": self.LL.LIGER_SHA}

    def lib_tol(self):
        return library_tolerances()

    def lib_tol_doc(self):
        return {op: {k: v for k, v in d.items() if k != "tol"} for op, d in LIB_TOL.items()}

    def mutants(self, op, cap):
        from experiments import mutations as MU
        return MU.generate(op, self.LL.read_source(self.src, op), cap=cap)

    def load(self, op, m):
        if m is None:
            return self.LL.load_op(self.src, op)
        return self.LL.load_op(self.src, op, m.source, tag=m.name.replace("#", "_"))

    def make_inputs(self, op, shape, dt, seed, kind, device):
        return make_inputs(op, shape, dt, seed, kind, device)

    def configurations(self, op):
        return self.ce_reductions if op == "cross_entropy" else ("default",)

    def configure_inputs(self, op, inp, config):
        if op == "cross_entropy":
            inp["reduction"] = config

    def configured_shape(self, op, shape, config):
        # One unreduced-loss configuration has >=64 independent rows for the statistical layer.
        if op == "cross_entropy" and config == "none" and tuple(shape) == SHAPES[op][0]:
            return (128, shape[1])
        return shape

    def run_kernel(self, mod, op, inp):
        return run_kernel(mod, op, inp, self.LL.scalar)

    def run_kernel_timed(self, mod, op, prepared_inputs):
        """T6 only: the timing driver already reset/cloned all mutable inputs outside its CUDA-event interval."""
        return run_kernel(mod, op, prepared_inputs, self.LL.scalar, clone_inputs=False)

    def torch_ref(self, op, inp):
        return torch_ref(op, inp)

    def numoracle_ref(self, op, inp):
        return numoracle_ref(op, inp)

    def reduction_length(self, op, shape):
        return reduction_length(op, shape)
