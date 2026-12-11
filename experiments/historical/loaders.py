"""Load pinned kernels without installing full model packages.

Liger source modules execute verbatim. Unsloth function/class/decorator source
segments execute verbatim; only unrelated model-patching imports are omitted.
The original complete source is retained beside every generated adapter.
"""
import ast
import functools
import importlib
import importlib.util
from pathlib import Path
import sys
import types

OPS = {'liger1329':'cross_entropy', 'liger1498':'layer_norm',
       'liger1433':'fused_linear_jsd', 'liger986':'geglu', 'liger92':'rms_norm'}


def package(name, path):
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    mod.__package__ = name
    mod.__spec__ = importlib.util.spec_from_loader(name, loader=None, is_package=True)
    sys.modules[name] = mod
    return mod


def clear(prefix):
    for k in list(sys.modules):
        if k == prefix or k.startswith(prefix+'.'):
            del sys.modules[k]


def load_liger(root, case, version):
    clear('liger_kernel')
    src = Path(root)/case/version/'src/liger_kernel'
    package('liger_kernel',src)
    package('liger_kernel.ops',src/'ops')
    if case == 'liger1433':
        # Select the original Triton registration, bypassing optional cuTile imports.
        registry = {}
        backend = package('liger_kernel.backends',src/'backends')
        class Capability:
            def __init__(self, **kw): self.metadata=kw
        def register(op, **kw):
            def deco(fn): registry[op]=fn; return fn
            return deco
        def dispatch(op, *args, impl=None, mode=None, **kw):
            if impl not in (None,'nvidia-triton'): raise ValueError(impl)
            return registry[op](*args, mode=mode, **kw)
        backend.Capability, backend.register_op, backend.dispatch = Capability,register,dispatch
        package('liger_kernel.functional',src/'functional')
        package('liger_kernel.ops.backends',src/'ops/backends')
        package('liger_kernel.ops.backends._triton',src/'ops/backends/_triton')
        importlib.import_module('liger_kernel.ops.backends._triton.jsd')
    return importlib.import_module('liger_kernel.ops.'+OPS[case])


def segments_through(source, end_name):
    """Copy AST source segments, not ast.unparse: arithmetic text is unchanged."""
    lines, chunks = source.splitlines(True), []
    for node in ast.parse(source).body:
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            continue
        start = min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])-1
        chunks.append(''.join(lines[start:node.end_lineno]))
        if getattr(node,'name',None) == end_name:
            return '\n'.join(chunks)
    raise ValueError('Missing terminal definition '+end_name)


def named_def(source, name):
    lines=source.splitlines(True)
    node=next(n for n in ast.parse(source).body if getattr(n,'name',None)==name)
    start=min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])-1
    return ''.join(lines[start:node.end_lineno])


def load_unsloth(root,case,version):
    import torch, triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh
    clear('unsloth')
    src=Path(root)/case/version/'unsloth/kernels'
    package('unsloth',src.parent)
    package('unsloth.kernels',src)
    op,end = ('cross_entropy_loss','fast_cross_entropy_loss') if case=='unsloth10616' else ('rms_layernorm','fast_rms_layernorm')
    original=(src/(op+'.py')).read_text()
    util=(src/'utils.py').read_text()
    name='unsloth.kernels.'+op
    m=types.ModuleType(name)
    m.__dict__.update(torch=torch,triton=triton,tl=tl,functools=functools,MAX_FUSED_SIZE=65536,next_power_of_2=triton.next_power_of_2,
                      triton_tanh=tanh,triton_cast=tl.cast,torch_gpu_device=torch.cuda.device,
                      is_hip=lambda:bool(torch.version.hip))
    # Original helper bodies. is_cdna may consult is_hip before CUDA-specific code.
    exec(compile(named_def(util,'calculate_settings'),str(src/'utils.py'),'exec'),m.__dict__)
    if case=='unsloth10616':
        exec(compile(named_def(util,'is_cdna'),str(src/'utils.py'),'exec'),m.__dict__)
    body=segments_through(original,end)
    adapter=src/(op+'_isolated.py')
    adapter.write_text(body)
    m.__file__=str(adapter)
    sys.modules[name]=m
    exec(compile(body,str(adapter),'exec'),m.__dict__)
    return m


def load_pair(root,case):
    fn=load_liger if case.startswith('liger') else load_unsloth
    return {v:fn(root,case,v) for v in ('before','after')}
