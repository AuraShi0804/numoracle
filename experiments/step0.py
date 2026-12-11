"""Task 2 step 0: GPU calibration (must take <= 5 min). Run before the mutation experiment.

    python -m experiments.step0 --out results/

(a) Math functions: lists every math function the Liger kernels call (grep of the pinned sources) with its lowering,
    confirms the lowering in the PTX of the compiled kernels, evaluates each function in a tiny Triton kernel on 2^22
    inputs against float64 and reports max(|err| / profile bound). > 1: STOP (exit code 2). 0.5 .. 1: flagged.
(b) Accumulation: tl.dot and torch.matmul with bf16 inputs ~ U(0, 1), fp32 accumulation, K in {256, 1024, 4096, 16384}:
    mean signed error / (u_fp32 S) with its standard error, and the acc_mode to use for tl.dot.
"""
import argparse
import math
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numoracle.shadow as no                                      # noqa: E402
from experiments import liger_loader as LL                         # noqa: E402
from experiments import mutations as MU                            # noqa: E402

U32 = 2.0 ** -24
LOWERING = {
    "tl.exp": "ex2.approx.f32 of x*log2(e) (triton_fast)",
    "tl.exp2": "ex2.approx.f32 (triton_fast)",
    "tl.sigmoid": "1/(1+exp(-x)): ex2.approx + div.full (triton_fast)",
    "tl.log": "lg2.approx.f32 * ln2 (triton_fast)",
    "tl.sqrt": "sqrt.approx.f32 (triton_fast)",
    "tl.rsqrt": "rsqrt.approx.f32 (triton_fast)",
    "fp32 /": "div.full.f32 (triton_fast)",
    "libdevice rsqrt": "__nv_rsqrtf (accurate)",
    "libdevice tanh": "__nv_tanhf (accurate)",
}
PATTERNS = {"tl.exp": r"tl\.exp\(", "tl.exp2": r"tl\.exp2\(", "tl.sigmoid": r"tl\.sigmoid\(", "tl.log": r"tl\.log\(",
            "tl.sqrt": r"tl\.sqrt\(", "tl.rsqrt": r"tl\.rsqrt\(", "libdevice rsqrt": r"(?<![\w.])rsqrt\(",
            "libdevice tanh": r"(?<![\w.])tanh\(", "fp32 /": r"[^/]/[^/]"}


def inventory(src):
    """Per op and executed kernel: math functions found in the kernel source."""
    import ast
    rows = []
    for op in LL.OPS:
        text = LL.read_source(src, op)
        tree = ast.parse(text)
        for fn in MU._jit_functions(tree, MU.KERNELS[op]):
            body = ast.get_source_segment(text, fn)
            body = "\n".join(l.split("#")[0] for l in body.splitlines()[1:] if '"""' not in l)
            found = [k for k, p in PATTERNS.items() if re.search(p, body)]
            rows.append((op, fn.name, found))
    return rows


def ptx_check(src, device):
    """Compile/run each correct op once and grep the PTX of its kernels for the expected instructions."""
    from experiments import liger_subjects as LS
    out = {}
    for op in LL.OPS:
        mod = LL.load_op(src, op)
        inp = LS.make_inputs(op, LS.SHAPES[op][1], "bf16", 0, "gauss", device)
        LS.run_kernel(mod, op, inp)
        for name in MU.KERNELS[op]:
            fn = getattr(mod, name, None)
            ptx = ""
            try:
                for cache in getattr(fn, "device_caches", {}).values():
                    for k in cache[0].values():
                        ptx += k.asm.get("ptx", "")
            except Exception:
                pass
            ins = sorted(set(re.findall(r"(ex2\.approx[\w.]*|lg2\.approx[\w.]*|div\.(?:full|rn|approx)[\w.]*|"
                                         r"rsqrt\.approx[\w.]*|sqrt\.(?:approx|rn)[\w.]*|tanh\.approx[\w.]*|__nv_\w+)", ptx)))
            out[(op, name)] = ins if ptx else ["(no PTX captured)"]
    return out


# ---------------------------------------------------------------------------- function accuracy
def _kernels():
    if os.environ.get("TRITON_INTERPRET") == "1":
        from experiments import _interp_shims
        _interp_shims.patch_interpreter()
    import triton
    import triton.language as tl
    try:
        from triton.language.extra.libdevice import rsqrt as ld_rsqrt, tanh as ld_tanh
    except Exception:
        from triton.language.extra.cuda.libdevice import rsqrt as ld_rsqrt, tanh as ld_tanh
    LOG2E: tl.constexpr = 1.4426950408889634

    @triton.jit
    def unary(x_ptr, y_ptr, n, WHICH: tl.constexpr, BLOCK: tl.constexpr):
        o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = o < n
        x = tl.load(x_ptr + o, mask=m, other=1.0)
        if WHICH == 0:
            y = tl.exp(x)
        elif WHICH == 1:
            y = tl.exp2(x * 1.4426950408889634)
        elif WHICH == 2:
            y = tl.sigmoid(x)
        elif WHICH == 3:
            y = x * tl.sigmoid(x)
        elif WHICH == 4:
            y = tl.log(x)
        elif WHICH == 5:
            y = tl.sqrt(x)
        elif WHICH == 6:
            y = tl.rsqrt(x)
        elif WHICH == 7:
            y = ld_rsqrt(x)
        elif WHICH == 8:
            y = ld_tanh(x)
        else:
            y = tl.math.sqrt_rn(x)
        tl.store(y_ptr + o, y, mask=m)

    @triton.jit
    def binary(a_ptr, b_ptr, y_ptr, n, RN: tl.constexpr, BLOCK: tl.constexpr):
        o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = o < n
        a = tl.load(a_ptr + o, mask=m, other=1.0)
        b = tl.load(b_ptr + o, mask=m, other=1.0)
        if RN:
            y = tl.math.div_rn(a, b)
        else:
            y = a / b
        tl.store(y_ptr + o, y, mask=m)

    @triton.jit
    def dot(a_ptr, b_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pm, pn = tl.program_id(0), tl.program_id(1)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            a = tl.load(a_ptr + rm[:, None] * K + (k + rk)[None, :])
            b = tl.load(b_ptr + (k + rk)[:, None] * N + rn[None, :])
            acc = tl.dot(a, b, acc)
        tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)
    return unary, binary, dot


FUNCS = [  # (label, WHICH, input sampler, exact f in float64, profile, name for the bound)
    ("tl.exp", 0, "lin:-30:30", torch.exp, "triton_fast", "exp"),
    ("tl.exp2(x*log2e)", 1, "lin:-30:30", torch.exp, "triton_fast", "exp"),
    ("tl.sigmoid", 2, "lin:-30:30", torch.sigmoid, "triton_fast", "sigmoid"),
    ("x*tl.sigmoid(x) (silu)", 3, "lin:-30:30", lambda t: t * torch.sigmoid(t), "triton_fast", "silu"),
    ("tl.log", 4, "log:-60:60", torch.log, "triton_fast", "log"),
    ("tl.sqrt", 5, "log:-60:60", torch.sqrt, "triton_fast", "sqrt"),
    ("tl.rsqrt", 6, "log:-60:60", torch.rsqrt, "triton_fast", "rsqrt"),
    ("libdevice rsqrt", 7, "log:-60:60", torch.rsqrt, "accurate", "rsqrt"),
    ("libdevice tanh", 8, "lin:-20:20", torch.tanh, "accurate", "tanh"),
]


def _sample(spec, n, g, device):
    kind, lo, hi = spec.split(":")
    u = torch.rand(n, generator=g, dtype=torch.float64).to(device)
    if kind == "lin":
        return (float(lo) + (float(hi) - float(lo)) * u).float()
    return torch.exp2(float(lo) + (float(hi) - float(lo)) * u).float()


def _bound(name, prof, x64):
    """A5.10 profile bound plus max(eta, 2^-96); point interval has E1 = 0."""
    import numoracle.formats as fm
    pb = no._lib_point_bound(name, x64, prof, fm.FP32.u)
    return pb + no._lib_abs_floor(name, prof, fm.FP32)


def _math_inputs(spec, n, g, device):
    """Retain positive-domain sampling; signed functions cover [-100,100] and explicit tail anchors."""
    signed = spec.startswith("lin:")
    x = _sample("lin:-100:100" if signed else spec, n, g, device)
    anchors = [0., 1., 30., 60., 80., 88.5, 89., 90., 100.] if signed else [1., 30., 60., 80., 88.5, 89., 90., 100.]
    if signed:
        anchors += [-v for v in anchors[1:]]
    return torch.cat([x, torch.tensor(anchors, dtype=torch.float32, device=device)])


def _accuracy_record(label, prof, x, y, exact, bound):
    """Do not discard nonfinite kernel outputs when the exact answer is representable.

    True fp32 output overflow is outside the finite-output contract and counted explicitly.
    This distinction matters for exp(+100) versus the hidden overflow in sigmoid(-90).
    """
    representable = torch.isfinite(exact) & (exact.abs() <= torch.finfo(torch.float32).max)
    err = (y.double() - exact).abs()
    r = err[representable] / bound[representable]
    r = torch.nan_to_num(r, nan=math.inf, posinf=math.inf, neginf=math.inf)
    invalid = (~torch.isfinite(exact)).any() | (~torch.isfinite(bound[representable])).any() | (bound[representable] <= 0).any()
    ratio = math.inf if bool(invalid) or r.numel() == 0 else float(r.max())
    absolute = torch.nan_to_num(err[representable], nan=math.inf, posinf=math.inf)
    return dict(function=label, profile=prof, n=x.numel(), checked=int(representable.sum()),
                output_overflow_excluded=int((~representable & torch.isfinite(exact)).sum()),
                nonfinite_output=int((representable & ~torch.isfinite(y)).sum()),
                min_input=float(x.min()), max_input=float(x.max()),
                max_ratio=ratio, max_abs_error=float(absolute.max()) if absolute.numel() else math.inf)


def accuracy(device, n=1 << 22, BLOCK=1024, funcs=None, evidence=None):
    unary, binary, _ = _kernels()
    g = torch.Generator().manual_seed(0)
    rows = []

    def record(label, prof, x, y, exact, bound):
        row = _accuracy_record(label, prof, x, y, exact, bound)
        rows.append((label, prof, row["max_ratio"], row["max_abs_error"]))
        if evidence is not None:
            evidence.append(row)

    for label, which, spec, f, prof, name in (funcs or FUNCS):
        x = _math_inputs(spec, n, g, device)
        y = torch.empty_like(x)
        unary[(triton_cdiv(x.numel(), BLOCK),)](x, y, x.numel(), WHICH=which, BLOCK=BLOCK)
        x64 = x.double()
        ex = f(x64)
        B = _bound(name, prof, x64)
        record(label, prof, x, y, ex, B)
    # sqrt_rn and div_rn must be correctly rounded: |err| <= ulp/2
    import numoracle.formats as fm
    x = _math_inputs("log:-60:60", n, g, device)
    y = torch.empty_like(x)
    unary[(triton_cdiv(x.numel(), BLOCK),)](x, y, x.numel(), WHICH=9, BLOCK=BLOCK)
    ex = torch.sqrt(x.double())
    record("tl.math.sqrt_rn", "correctly rounded", x, y, ex, fm.ulp(ex, "fp32") / 2)
    a = _sample("log:-40:40", n, g, device) * torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0).to(device)
    b = _sample("log:-40:40", n, g, device) * torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0).to(device)
    a = torch.cat([a, torch.tensor([2.**-126, -2.**-126, 2.**-100, -2.**-100, 1., -1.], device=device)])
    b = torch.cat([b, torch.full((6,), 100., device=device)])
    q = a.double() / b.double()
    for rn_mode, label in ((False, "fp32 / (div.full)"), (True, "tl.math.div_rn")):
        y = torch.empty_like(a)
        binary[(triton_cdiv(a.numel(), BLOCK),)](a, b, y, a.numel(), RN=rn_mode, BLOCK=BLOCK)
        if rn_mode:
            record(label, "correctly rounded", a, y, q, fm.ulp(q, "fp32") / 2)
        else:
            B = 4 * U32 * q.abs() + no._lib_abs_floor("div", "triton_fast")
            record(label, "triton_fast", a, y, q, B)
    return rows


def triton_cdiv(a, b):
    return (a + b - 1) // b


def accumulation(device, Ks=(256, 1024, 4096, 16384), M=64, N=64):
    _, _, dot = _kernels()
    g = torch.Generator().manual_seed(1)
    rows = []
    for K in Ks:
        A = torch.rand(M, K, generator=g).to(device).to(torch.bfloat16)
        B = torch.rand(K, N, generator=g).to(device).to(torch.bfloat16)
        exact = A.double() @ B.double()
        S = exact                                                      # inputs >= 0: S = |A| @ |B|
        C = torch.empty(M, N, device=device, dtype=torch.float32)
        dot[(M // 64, N // 64)](A, B, C, M, N, K, BM=64, BN=64, BK=32)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        Ct = torch.matmul(A.float(), B.float())                    # fp32 GEMM of the bf16 values
        Cb = torch.matmul(A, B, out_dtype=torch.float32) if _has_out_dtype(device) else None
        for label, out in (("tl.dot", C), ("torch.matmul fp32", Ct), ("torch.matmul bf16->fp32", Cb)):
            if out is None:
                continue
            z = ((out.double() - exact) / (U32 * S)).flatten()
            mean, se = float(z.mean()), float(z.std() / math.sqrt(z.numel()))
            rows.append((label, K, mean, se, float(((out.double() - exact).abs() / (U32 * S)).max())))
    return rows


def _has_out_dtype(device="cuda"):
    try:
        torch.matmul(torch.zeros(1, 1, dtype=torch.bfloat16, device=device), torch.zeros(1, 1, dtype=torch.bfloat16, device=device),
                     out_dtype=torch.float32)
        return True
    except Exception:
        return False


def pick_acc_mode(rows):
    """A5.7 two-sided sample diagnostic (not a proof of hardware rounding semantics).

    RN requires no significant bias in either direction. Negative-only bias can select
    an RZ profile only when one common power-of-two block covers every measured K.
    Unsupported, missing or non-finite evidence stops rather than silently selecting RN.
    """
    tl_rows = [r for r in rows if r[0] == "tl.dot"]
    if not tl_rows:
        raise ValueError("no tl.dot calibration evidence; cannot select rn")
    if any(K <= 0 or se < 0 or mx < 0 or not all(math.isfinite(v) for v in (m,se,mx))
           for _,K,m,se,mx in tl_rows):
        raise ValueError("invalid or non-finite tl.dot calibration evidence")
    positive = [K for _,K,m,se,_ in tl_rows if m > 4*se]
    negative = [K for _,K,m,se,_ in tl_rows if m < -4*se]
    if positive:
        raise ValueError(f"positive bias at K={positive}; negative bias at K={negative}; no supported accumulator profile")
    if not negative:
        return "rn", "two-sided check: -4 SE <= mean <= 4 SE at every measured K (empirical evidence only)"
    fitting = [1 << j for j in range(21)
               if all(math.ceil(K/(1 << j))*2 >= mx for _,K,_,_,mx in tl_rows)]
    if not fitting:
        raise ValueError(f"negative bias at K={negative}, but no common RZ block profile covers the errors")
    blk = max(fitting)
    evidence = [(K, mx, math.ceil(K/blk)*2) for _,K,_,_,mx in tl_rows]
    return ("rz",blk), f"two-sided check: negative bias at K={negative}, no positive bias; (K,max abs z,bound)={evidence}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--liger-dir", default=os.path.join("third_party", "Liger-Kernel"))
    args = ap.parse_args(argv)
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    src = LL.ensure_checkout(args.liger_dir)
    lines = ["# Step 0: GPU calibration", "",
             f"device {torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'}; torch {torch.__version__}; "
             f"triton {__import__('triton').__version__}; Liger {LL.LIGER_SHA[:12]}", ""]
    lines += ["## (a) Math functions in the Liger kernels", "", "| op | kernel | function | lowering | PTX evidence |",
              "|---|---|---|---|---|"]
    inv = inventory(src)
    try:
        ptx = ptx_check(src, args.device)
    except Exception as e:
        ptx = {}
        lines.append(f"(PTX check failed: {e!r})")
    for op, k, found in inv:
        ev = ", ".join(ptx.get((op, k), [])) or "-"
        if not found:
            lines.append(f"| {op} | {k} | none | - | {ev} |")
        for f_ in found:
            lines.append(f"| {op} | {k} | {f_} | {LOWERING[f_]} | {ev} |")
    lines += ["", "Function accuracy on 2^22 random inputs plus explicit extremes, including signed |x| through 100:",
              "A5.10: LIB = profile bound + max(eta, 2^-96). Correctly rounded sqrt/div retain their half-ulp check.",
              "True fp32 output overflow is outside the finite-output contract and counted below; nonfinite outputs for representable answers STOP.", "",
              "| function | profile | max ratio | max abs err | status |", "|---|---|---|---|---|"]
    evidence = []
    acc = accuracy(args.device, evidence=evidence)
    stop = False
    for label, prof, ratio, err in acc:
        if prof == "correctly rounded":           # ratio = max |err| / (ulp/2): exactly 1 is expected
            st = "STOP (> 1)" if ratio > 1 + 1e-9 else "ok (correctly rounded)"
        else:
            st = "STOP (> 1)" if ratio > 1 else ("FLAG (0.5 .. 1)" if ratio > 0.5 else "ok")
        stop |= ratio > (1 + 1e-9 if prof == "correctly rounded" else 1)
        lines.append(f"| {label} | {prof} | {ratio:.3f} | {err:.3g} | {st} |")
    lines += ["", "| function | total | checked | output overflow excluded | nonfinite output in domain | input min | input max |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in evidence:
        lines.append(f"| {r['function']} | {r['n']} | {r['checked']} | {r['output_overflow_excluded']} | "
                     f"{r['nonfinite_output']} | {r['min_input']:.6g} | {r['max_input']:.6g} |")
    lines += ["", "## (b) Accumulation, bf16 inputs ~ U(0,1), fp32 accumulation (z = (C - exact) / (u_fp32 S))", "",
              "| implementation | K | mean z | standard error | max abs z |", "|---|---|---|---|---|"]
    rows = accumulation(args.device)
    for label, K, m, se, mx in rows:
        lines.append(f"| {label} | {K} | {m:+.3f} | {se:.3f} | {mx:.2f} |")
    try:
        mode, why = pick_acc_mode(rows)
    except ValueError as exc:
        mode, why, stop = "STOP", str(exc), True
    lines += ["", f"**acc_mode for tl.dot: {mode}** ({why})", "", f"step 0 took {time.time() - t0:.0f} s"]
    if stop:
        lines += ["", "**STOP: a math profile or accumulator calibration failed. Do not run the mutation experiment; send this "
                  "output back.**"]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out, "step0.md"), "w") as f:
        f.write(text + "\n")
    if stop:
        sys.exit(2)


if __name__ == "__main__":
    main()
