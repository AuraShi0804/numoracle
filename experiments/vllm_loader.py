"""Load vLLM's Mamba2 SSD Triton ops (Task 2b) at two pinned commits without importing the vllm package.

Stub trick (Task 2 spec): stub modules for `vllm`, `vllm.triton_utils` (exposing triton / tl), `vllm._custom_ops` and
`vllm.attention.backends.utils` (PAD_SLOT_ID, imported by mamba_ssm.py); the op modules are executed from the checkout
under a fresh package name per variant, so a mutated file (or the other commit) never leaks into another variant.

Autotuning is replaced by a pinned config per kernel (PINS): every config in the kernels' autotune lists is a valid
launch, and pinning keeps compile time bounded when ~100 variants are loaded (re-tuning every variant on every shape
would not fit the 60-minute budget). Equivalent mutants "E-config" pin a different config of one kernel.
"""
import ast
import contextlib
import importlib.util
import itertools
import os
import subprocess
import sys
import types

VLLM_REPO = "https://github.com/vllm-project/vllm.git"
BASE_SHA = "1891a265d316217f9c1e552cf7c380ef5bf1eec1"      # pre-fix base of PR #21783
FIX_SHA = "46ae7f666699496f45c0349b87f08d5119720951"       # post-fix merge of PR #21783
OPS_REL = os.path.join("vllm", "model_executor", "layers", "mamba", "ops")
KERNEL_FILES = ("ssd_bmm", "ssd_chunk_state", "ssd_state_passing", "ssd_chunk_scan")
SPARSE = ["vllm/model_executor/layers/mamba/ops/", "tests/kernels/mamba/test_mamba_ssm_ssd.py",
          "vllm/v1/attention/backends/mamba_attn.py"]
# pinned launch configs (kwargs of one entry of each kernel's autotune list)
PINS = {
    "_chunk_cumsum_fwd_kernel": {"BLOCK_SIZE_H": 8},
    "_chunk_state_fwd_kernel": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
    "_chunk_state_varlen_kernel": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
    "_state_passing_fwd_kernel": {"BLOCK_SIZE": 64},
    "_bmm_chunk_fwd_kernel": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
    "_chunk_scan_fwd_kernel": {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
}
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
_COUNTER = itertools.count()


def ensure_checkout(root, sha):
    """Shallow, sparse fetch of one commit into <root>/vllm_<sha[:8]> (if missing). Returns that directory."""
    d = os.path.join(root, f"vllm_{sha[:8]}")
    if not os.path.isdir(os.path.join(d, OPS_REL)):
        os.makedirs(d, exist_ok=True)
        run = lambda *a: subprocess.run(["git", "-C", d, *a], check=True, capture_output=True, text=True)
        if not os.path.isdir(os.path.join(d, ".git")):
            run("init", "-q")
            run("remote", "add", "origin", VLLM_REPO)
        run("config", "core.sparseCheckout", "true")
        with open(os.path.join(d, ".git", "info", "sparse-checkout"), "w") as f:
            f.write("\n".join(SPARSE) + "\n")
        run("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", sha)
        run("checkout", "-q", "FETCH_HEAD")
    return d


def read_kernel_source(root_dir, name):
    with open(os.path.join(root_dir, OPS_REL, name + ".py")) as f:
        return f.read()


class _Pinned:
    """Stand-in for triton.autotune(...)(fn): always launches one fixed config."""

    def __init__(self, fn, cfg):
        self.fn = fn
        self.cfg = cfg
        self.__name__ = getattr(fn, "__name__", "kernel")

    def run(self, *args, grid, warmup=False, **kwargs):
        kw = dict(kwargs)
        kw.update(self.cfg.all_kwargs() if hasattr(self.cfg, "all_kwargs") else
                  dict(self.cfg.kwargs, num_warps=self.cfg.num_warps, num_stages=self.cfg.num_stages))
        return self.fn.run(*args, grid=grid, warmup=warmup, **kw)

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.run(*args, grid=grid, **kwargs)


def _kernel_name(fn):
    f = fn
    while hasattr(f, "fn"):
        f = f.fn
    return getattr(f, "__name__", "?")


def _triton_proxy(pins):
    import triton

    class Proxy(types.ModuleType):
        def __getattr__(self, k):
            return getattr(triton, k)

    p = Proxy("triton")

    def autotune(configs, key=None, **kw):
        def deco(fn):
            name = _kernel_name(fn)
            want = pins.get(name)
            cfg = next((c for c in configs if want is not None and c.kwargs == want), None)
            if cfg is None:
                if want is not None:
                    raise ValueError(f"pinned config {want} is not in the autotune list of {name}")
                cfg = configs[0]
            return _Pinned(fn, cfg)
        return deco
    p.autotune = autotune
    return p


def _install_stubs():
    import triton
    import triton.language as tl
    if "vllm" in sys.modules and getattr(sys.modules["vllm"], "_numoracle_stub", False):
        return
    for name in ("vllm", "vllm.attention", "vllm.attention.backends"):
        m = types.ModuleType(name)
        m.__path__ = []
        m._numoracle_stub = True
        sys.modules[name] = m
    tu = types.ModuleType("vllm.triton_utils")
    tu.triton, tu.tl, tu.HAS_TRITON = triton, tl, True
    sys.modules["vllm.triton_utils"] = tu
    sys.modules["vllm._custom_ops"] = types.ModuleType("vllm._custom_ops")
    bu = types.ModuleType("vllm.attention.backends.utils")
    bu.PAD_SLOT_ID = -1
    sys.modules["vllm.attention.backends.utils"] = bu
    if INTERPRET:                                        # the launchers enter torch.cuda.device(...) unconditionally
        import torch
        torch.cuda.device = lambda idx: contextlib.nullcontext()
        patch_interpreter_bf16()


def patch_interpreter_bf16():
    """CPU interpreter only (Triton 3.8; compiled kernels are unaffected). The interpreter keeps bf16 tensors as raw
    uint16 bits, which breaks bf16 numerics in three places; this makes them behave like compiled Triton:
    1. tl.dot multiplies the bit patterns as integers -> widen bf16 operands to fp32 first (exact);
    2. the fp32 -> bf16 cast (.to(tl.bfloat16) and the implicit cast of tl.store) truncates toward zero, while compiled
       Triton rounds to nearest even -> cast with torch (round to nearest even);
    3. elementwise float ops / comparisons on bf16 operate on the bits, and bf16 scalar constants are missing ->
       compute in fp32 and round the result to bf16 (as compiled Triton does for bf16 arithmetic)."""
    import numpy as np
    import torch
    import triton.language as tl
    from triton.runtime import interpreter as TI
    B = TI.InterpreterBuilder
    if getattr(B.create_dot, "_numoracle_patch", False):
        return
    orig_dot, orig_cast, orig_bin, orig_un = B.create_dot, B.cast_impl, B.binary_op, B.unary_op

    def is_bf16(h):
        return h.get_element_ty() == tl.bfloat16

    def widen(h):
        if is_bf16(h):
            return TI.TensorHandle((np.asarray(h.data).astype(np.uint32) << 16).view(np.float32), tl.float32)
        return h

    def narrow(data):
        t = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32)).to(torch.bfloat16)
        return TI.TensorHandle(t.view(torch.int16).numpy().view(np.uint16), tl.bfloat16)

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        return orig_dot(self, widen(a), widen(b), d, input_precision, max_num_imprecise_acc)

    def cast_impl(self, src, dst_type):
        if src.dtype.scalar == tl.float32 and dst_type.scalar == tl.bfloat16:
            return narrow(src.data)
        return orig_cast(self, src, dst_type)

    def binary_op(self, lhs, rhs, op):
        if is_bf16(lhs) or is_bf16(rhs):
            out = orig_bin(self, widen(lhs), widen(rhs), op)
            return narrow(out.data) if out.data.dtype == np.float32 else out
        return orig_bin(self, lhs, rhs, op)

    def unary_op(self, arg, op):
        if is_bf16(arg):
            out = orig_un(self, widen(arg), op)
            return narrow(out.data) if out.data.dtype == np.float32 else out
        return orig_un(self, arg, op)

    create_dot._numoracle_patch = True
    B.create_dot, B.cast_impl, B.binary_op, B.unary_op = create_dot, cast_impl, binary_op, unary_op
    B.get_bf16 = lambda self, value: narrow(np.array([value], dtype=np.float32))


def _exec_module(pkg, name, source, path):
    mod = types.ModuleType(f"{pkg}.{name}")
    mod.__file__ = path
    mod.__package__ = pkg
    sys.modules[mod.__name__] = mod
    exec(compile(source, path, "exec"), mod.__dict__)
    return mod


def load_ssd(root_dir, sources=None, pins=None, tag=None, mut_dir=None):
    """Load the SSD ops of one checkout. sources = {file: replacement source} (mutants); pins overrides PINS for
    E-config variants. Returns the ssd_combined module (mamba_chunk_scan_combined)."""
    import triton
    _install_stubs()
    sources = sources or {}
    pk = dict(PINS)
    pk.update(pins or {})
    pkg = f"vllm_ssd_{tag or next(_COUNTER)}"
    ops_dir = os.path.join(root_dir, OPS_REL)
    p = types.ModuleType(pkg)
    p.__path__ = [ops_dir]
    sys.modules[pkg] = p
    tu = sys.modules["vllm.triton_utils"]
    old = tu.triton
    tu.triton = _triton_proxy(pk)
    try:
        for name in ("mamba_ssm",) + KERNEL_FILES + ("ssd_combined",):
            path = os.path.join(ops_dir, name + ".py")
            if name in sources:
                # Triton reads the source of @jit functions with inspect: give mutants a real file
                md = mut_dir or os.path.join(ops_dir, "_mutants")
                os.makedirs(md, exist_ok=True)
                path = os.path.join(md, f"{name}_{pkg}.py")
                with open(path, "w") as f:
                    f.write(sources[name])
                src = sources[name]
            else:
                with open(path) as f:
                    src = f.read()
            _exec_module(pkg, name, src, path)
    finally:
        tu.triton = old
    return sys.modules[f"{pkg}.ssd_combined"]


def _extract(path, names):
    """Execute only the named top-level functions of a file (no imports of the file's module-level dependencies
    except those the functions need, supplied below)."""
    with open(path) as f:
        src = f.read()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    import math
    import torch
    import torch.nn.functional as F
    from einops import rearrange, repeat
    ns = dict(math=math, torch=torch, F=F, rearrange=rearrange, repeat=repeat)
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)
    return ns


def chunk_indices_offsets_fn(root_dir):
    return _extract(os.path.join(root_dir, "vllm", "v1", "attention", "backends", "mamba_attn.py"),
                    {"_query_start_loc_to_chunk_indices_offsets"})["_query_start_loc_to_chunk_indices_offsets"]


def torch_reference_fns(root_dir):
    ns = _extract(os.path.join(root_dir, "tests", "kernels", "mamba", "test_mamba_ssm_ssd.py"),
                  {"segsum", "ssd_minimal_discrete"})
    return ns["ssd_minimal_discrete"]
