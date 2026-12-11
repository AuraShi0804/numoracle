"""Load Liger-Kernel op modules without executing package __init__ side effects, optionally from mutated source.

Stub trick (Task 2 spec): m = types.ModuleType(name); m.__path__ = [src_dir]; sys.modules[name] = m for every package
level, then importlib. A mutated module is compiled from its source text under a fresh module name inside the stub
package, so relative imports (liger_kernel.ops.utils, ...) resolve to the pinned checkout.

CPU dry runs (TRITON_INTERPRET=1) get small shims that only exist for the interpreter: libdevice rsqrt/tanh are
replaced by tl.* equivalents and float scalar arguments get a .to() method. GPU runs use the original code paths.
"""
import importlib
import importlib.util
import itertools
import os
import sys
import types

LIGER_REPO = "https://github.com/linkedin/Liger-Kernel.git"
LIGER_SHA = "91e51dfd9c29c84175688c90776026c7df449c3f"      # pinned commit (2026-10-04)
OPS = ("rms_norm", "layer_norm", "swiglu", "geglu", "cross_entropy", "rope")
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
_COUNTER = itertools.count()


def ensure_checkout(root):
    """Clone Liger-Kernel at the pinned SHA into root (if missing). Returns the src dir."""
    import subprocess
    if not os.path.isdir(os.path.join(root, ".git")):
        subprocess.run(["git", "clone", "-q", LIGER_REPO, root], check=True)
    subprocess.run(["git", "-C", root, "checkout", "-q", LIGER_SHA], check=True)
    return os.path.join(root, "src")


def install_stubs(src):
    """Register stub packages liger_kernel and liger_kernel.ops pointing at the checkout."""
    base = os.path.join(src, "liger_kernel")
    for name, path in (("liger_kernel", base), ("liger_kernel.ops", os.path.join(base, "ops"))):
        if name not in sys.modules or getattr(sys.modules[name], "__path__", None) != [path]:
            m = types.ModuleType(name)
            m.__path__ = [path]
            sys.modules[name] = m
    return base


def op_path(src, op):
    return os.path.join(src, "liger_kernel", "ops", f"{op}.py")


def read_source(src, op):
    with open(op_path(src, op)) as f:
        return f.read()


class Scalar(float):
    """float with .to(dtype) (interpreter only: Triton's interpreter passes Python floats unchanged, while compiled
    kernels receive fp32 scalars; .to() returns a 0-d tensor of that dtype so type promotion matches the GPU)."""

    def to(self, dt):
        import triton.language as tl
        return tl.full((), float(self), dt)


def scalar(x):
    return Scalar(x) if INTERPRET else x


def _interpreter_shims(mod):
    from experiments import _interp_shims as shim
    shim.patch_interpreter()
    mod.float = Scalar                      # wrappers call float(gate_multiplier); the kernels call .to() on it
    if hasattr(mod, "rsqrt"):
        mod.rsqrt = shim.rsqrt
    if hasattr(mod, "tanh"):
        mod.tanh = shim.tanh


def load_op(src, op, source=None, tag=None):
    """Import liger_kernel.ops.<op> (source=None) or a module compiled from `source` (a mutant)."""
    install_stubs(src)
    if source is None:
        mod = importlib.import_module(f"liger_kernel.ops.{op}")
    else:
        name = f"liger_kernel.ops._mut_{op}_{tag or next(_COUNTER)}"
        path = op_path(src, op)
        spec = importlib.util.spec_from_loader(name, loader=None, origin=path)
        mod = importlib.util.module_from_spec(spec)
        mod.__file__ = path.replace(".py", f"_{tag or 'mut'}.py")
        mod.__package__ = "liger_kernel.ops"
        sys.modules[name] = mod
        # Triton reads the source of @jit functions with inspect; give it a real file to read
        mut_dir = os.path.join(os.path.dirname(path), "_mutants")
        os.makedirs(mut_dir, exist_ok=True)
        mut_file = os.path.join(mut_dir, f"{op}_{tag or next(_COUNTER)}.py")
        with open(mut_file, "w") as f:
            f.write(source)
        mod.__file__ = mut_file
        code = compile(source, mut_file, "exec")
        exec(code, mod.__dict__)
    if INTERPRET:
        _interpreter_shims(mod)
    return mod
