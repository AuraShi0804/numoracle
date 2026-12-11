"""Load pinned Unsloth eager kernels with stub packages, without importing model patchers.

Only named upstream definitions/constants and their jit/heuristics assignments execute.
Their numerical bodies are unchanged. Unused model integrations and torch.library registrations
are excluded; each mutant lives in its own module. CPU interpreter shims never affect GPU runs.
"""
import ast
import contextlib
import hashlib
import itertools
import os
from pathlib import Path
import subprocess
import sys
import types

from experiments.unsloth_sources import SOURCE_BLOBS, UNSLOTH_SHA

UNSLOTH_REPO = 'https://github.com/unslothai/unsloth.git'
DEFAULT_ROOT = 'third_party/unsloth_' + UNSLOTH_SHA[:8]
FILES = dict(rms_layernorm='rms_layernorm', rope='rope_embedding', swiglu='swiglu',
             geglu='geglu', cross_entropy='cross_entropy_loss')
KERNELS = dict(rms_layernorm=['_rms_layernorm_forward', '_rms_layernorm_backward'],
               rope=['_rope_embedding'], swiglu=['_fg_kernel', '_DWf_DW_dfg_kernel'],
               geglu=['_approx_forward_kernel', '_approx_backward_kernel'],
               cross_entropy=['_cross_entropy_forward', '_cross_entropy_backward'])
DEFINITIONS = dict(
    rms_layernorm=KERNELS['rms_layernorm'] + ['_gemma_rms_layernorm_forward', '_rms_forward', '_rms_backward'],
    rope=KERNELS['rope'] + ['_rope_rows'],
    swiglu=KERNELS['swiglu'] + ['swiglu_fg_kernel', 'swiglu_DWf_DW_dfg_kernel', '_DWf_DW_dfg_traced'],
    geglu=KERNELS['geglu'] + ['geglu_approx_forward_kernel', 'geglu_approx_backward_kernel'],
    cross_entropy=KERNELS['cross_entropy'] + ['_chunked_cross_entropy_forward', 'Fast_CrossEntropyLoss'])
CONSTANTS = {'NUM_INT32_ELEMENTS', 'SAFE_INT32_BUFFER_MULTIPLIER', 'BLOCK_SIZE', 'INT32_SAFETY_BUFFER',
             'ROPE_GROUP_SIZE', '_eager_kernel'}
_COUNTER = itertools.count()


def verify_source(root):
    """A local source snapshot is also allowed, but every selected file must match its Git blob SHA."""
    root = Path(root)
    for name, expected in SOURCE_BLOBS.items():
        b = (root/name).read_bytes()
        actual = hashlib.sha1(f'blob {len(b)}\0'.encode() + b).hexdigest()
        if actual != expected:
            raise ValueError(f'pinned Unsloth source mismatch: {name}')
    return root


def ensure_checkout(root=DEFAULT_ROOT):
    root = Path(root)
    if all((root/p).is_file() for p in SOURCE_BLOBS):
        return verify_source(root)
    if root.exists() and any(root.iterdir()) and not (root/'.git').is_dir():
        raise ValueError(f'incomplete source snapshot: {root}; choose a fresh checkout directory')
    root.parent.mkdir(parents=True, exist_ok=True)
    if not (root/'.git').is_dir():
        subprocess.run(['git', 'init', '-q', str(root)], check=True)
        subprocess.run(['git', '-C', str(root), 'remote', 'add', 'origin', UNSLOTH_REPO], check=True)
    subprocess.run(['git', '-C', str(root), 'fetch', '-q', '--depth=1', 'origin', UNSLOTH_SHA], check=True)
    subprocess.run(['git', '-C', str(root), 'checkout', '-q', '--detach', 'FETCH_HEAD'], check=True)
    return verify_source(root)


def read_source(root, op):
    return (Path(root)/'unsloth/kernels'/f'{FILES[op]}.py').read_text()


def definition_source(source, names, constants=()):
    """Keep exact text and source line numbers for selected definitions; drop unrelated top-level effects."""
    names, constants = set(names), set(constants)
    lines = source.splitlines(keepends=True)
    keep = set()
    for n in ast.parse(source).body:
        yes = isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            yes = any(isinstance(t, ast.Name) and t.id in names | constants for t in targets)
        if yes:
            start = min([n.lineno] + [d.lineno for d in getattr(n, 'decorator_list', [])])
            keep.update(range(start, n.end_lineno+1))
    return ''.join(ln if i in keep else '\n' for i, ln in enumerate(lines, 1))


def _utilities(root):
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
    u = types.ModuleType('unsloth.kernels.utils')
    u.MAX_FUSED_SIZE = 65536
    u.next_power_of_2 = triton.next_power_of_2
    u.triton_cast = tl.cast
    u.triton_tanh = libdevice.tanh
    u.is_cdna = lambda: False  # This study targets CUDA G4/A100, not ROCm.
    u.torch_gpu_device = lambda device: contextlib.nullcontext() if str(device) == 'cpu' else __import__('torch').cuda.device(device)
    path = Path(root)/'unsloth/kernels/utils.py'
    exec(compile(definition_source(path.read_text(), ['calculate_settings']), str(path), 'exec'), u.__dict__)
    if os.environ.get('TRITON_INTERPRET') == '1':
        from experiments.vllm_loader import patch_interpreter_bf16
        from experiments._interp_shims import tanh
        patch_interpreter_bf16()
        u.triton_tanh = tanh  # libdevice is not implemented by the CPU interpreter.
        # Triton patches the language module during interpreted execution, but cannot
        # patch a saved alias to a language builtin. Resolve tl.cast at call time so
        # the interpreter's _semantic argument is supplied (COUNTEREXAMPLE_2).
        def interpreter_cast(*args, **kwargs):
            return tl.cast(*args, **kwargs)
        u.triton_cast = interpreter_cast
    return u


def load_op(root, op, source=None, tag=None):
    import torch
    import triton
    import triton.language as tl
    root = Path(root)
    for name, p in [('unsloth', root/'unsloth'), ('unsloth.kernels', root/'unsloth/kernels')]:
        stub = types.ModuleType(name)
        stub.__path__ = [str(p)]
        sys.modules[name] = stub
    utility = _utilities(root)
    sys.modules['unsloth.kernels.utils'] = utility
    original = read_source(root, op) if source is None else source
    selected = definition_source(original, DEFINITIONS[op] + ['_mut_rz'], CONSTANTS)
    # inspect.getsource (used by Triton) must see the exact selected body, also for mutants.
    ident = str(next(_COUNTER)) + '_' + (tag or 'correct').replace('#', '_').replace('-', '_')
    path = root/'unsloth/kernels/_numoracle'/f'{op}_{ident}.py'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(selected)
    mod = types.ModuleType(f'unsloth.kernels._study_{op}_{ident}')
    mod.__file__, mod.__package__ = str(path), 'unsloth.kernels'
    mod.__dict__.update(torch=torch, triton=triton, tl=tl, _eager_kernel=lambda k: k,
                        **{k: v for k, v in utility.__dict__.items() if not k.startswith('__')})
    sys.modules[mod.__name__] = mod
    exec(compile(selected, str(path), 'exec'), mod.__dict__)
    return mod
