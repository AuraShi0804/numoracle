"""Unsloth CPU contracts, precision plans, selected outputs, and mutation selection."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from experiments import mutations
from experiments import unsloth_subjects as U
from experiments.unsloth_loader import definition_source
from experiments.oracles import evaluate
from numoracle.check import check_kernel
from tests.unsloth_emulations import emulate

SHAPES = dict(rms_layernorm=(65, 127), swiglu=(4, 127), geglu=(4, 127),
              cross_entropy=(65, 127), rope=(1, 17, 4, 2, 48))


@pytest.mark.parametrize('dtype', ['bf16', 'fp16', 'fp32'])
@pytest.mark.parametrize('op', U.OPS)
def test_correct_emulation_matches_unmodified_bounds(op, dtype):
    inp = U.make_inputs(op, SHAPES[op], dtype, 42, 'gauss', 'cpu')
    configs = ('mean', 'none') if op == 'cross_entropy' else ('default',)
    for config in configs:
        if op == 'cross_entropy':
            inp['reduction'] = config
        ref = U.REFS[op](inp)
        out = emulate(op, inp)
        assert set(out) == set(ref) == set(U.torch_ref(op, inp))
        rep = check_kernel({k: (out[k], v) for k, v in ref.items()})
        assert rep['certified']['verdict'] == 'pass', (op, dtype, config, rep)
        assert all(r['statistical']['verdict'] != 'fail' for r in rep['outputs'].values()), rep
        assert rep['certified']['details']['N_tot'] == sum(o.numel() for o in out.values())


@pytest.mark.parametrize('dtype', ['bf16', 'fp16', 'fp32'])
def test_cross_entropy_exact_math_and_unreduced_rows(dtype):
    inp = U.make_inputs('cross_entropy', (65, 127), dtype, 1001, 'gauss', 'cpu')
    for reduction in ('mean', 'none'):
        inp['reduction'] = reduction
        ref = U.ref_cross_entropy(inp)
        x = inp['X'].double().requires_grad_(True)
        loss = F.cross_entropy(x, inp['target'], reduction=reduction)
        loss.backward(torch.ones_like(loss))
        torch.testing.assert_close(ref['loss'].v, loss.detach().reshape(-1), atol=2e-14, rtol=2e-14)
        torch.testing.assert_close(ref['grad'].v, x.grad, atol=2e-14, rtol=2e-14)


def test_library_tolerances_keep_output_and_missing_coverage():
    inp = U.make_inputs('rms_layernorm', (4, 15), 'fp32', 7, 'gauss', 'cpu')
    ref = U.ref_rms_layernorm(inp)
    outs = {k: s.v.clone() for k, s in ref.items()}
    truth = {k: v.clone() for k, v in outs.items()}
    # The forward output has a stricter absolute tolerance than dX.
    truth = {k: torch.zeros_like(v) for k, v in truth.items()}
    outs = {k: torch.full_like(v, .005) for k, v in outs.items()}
    flags, details = evaluate('fp32', 15, outs, truth, ref, U.library_tolerances()['rms_layernorm'])
    assert flags['library'] and not details['Y']['library'][0] and details['dX']['library'][0]
    flags, details = evaluate('fp32', 15, outs, truth, ref, {'fp32': {'dX': (1e-2, 0., 'fixture')}})
    assert flags['library'] is False and details['Y']['library'] is None
    assert evaluate('fp32', 15, outs, truth, ref, {'fp32': None})[0]['library'] is None


def test_loader_and_mutator_support_assignment_jit_without_top_level_effects():
    source = '''raise RuntimeError("do not execute model patchers")
def kernel(X, Y, n_cols, eps, BLOCK_SIZE):
    x = tl.load(X).to(tl.float32)
    y = tl.math.rsqrt(x + eps)
    tl.store(Y, y)
kernel = triton.jit(kernel)
def launch():
    kernel[(1,)](X, Y, n_cols, eps, BLOCK_SIZE = BLOCK_SIZE, num_warps = nw)
'''
    selected = definition_source(source, ['kernel', 'launch'])
    assert 'do not execute' not in selected
    # Keeping lines rather than compacting them preserves the original source locations.
    assert ast.parse(selected).body[0].lineno == 2
    ms = mutations.generate('fixture', source, cap=3, cfg=dict(kernels=['kernel'], launch=['kernel['], in_ptr='X',
                                                           flexible_launch_spacing=True))
    assert {'M1', 'M5', 'E-block', 'E-warps', 'E-stages'} <= {m.operator for m in ms}
    assert all(ast.parse(m.source) for m in ms)
    assert 'tl.math.rsqrt(x)' in next(m.source for m in ms if m.operator == 'M5')


@pytest.mark.parametrize('interpret', ['0', '1'])
def test_cast_alias_is_interpreter_only_and_resolves_patched_language(tmp_path, interpret):
    """Offline regression for COUNTEREXAMPLE_2; a tiny kernel uses the same stride cast."""
    kernel_dir = tmp_path/'unsloth/kernels'
    kernel_dir.mkdir(parents=True)
    (kernel_dir/'utils.py').write_text('def calculate_settings(n):\n    return n, 4\n')
    source = '''def _cross_entropy_forward(X, Y):
    off = triton_cast(tl.program_id(0), tl.int64)
    tl.store(Y + off, tl.load(X + off))
_cross_entropy_forward = triton.jit(_cross_entropy_forward)
'''
    code = f'''import os, torch
import triton.language as tl
from experiments.unsloth_loader import load_op
m = load_op({str(tmp_path)!r}, 'cross_entropy', source={source!r})
if os.environ['TRITON_INTERPRET'] == '1':
    x = torch.arange(3, dtype=torch.float32)
    y = torch.empty_like(x)
    m._cross_entropy_forward[(3,)](x, y)
    assert torch.equal(x, y)
else:
    assert m.triton_cast is tl.cast
'''
    result = subprocess.run([sys.executable, '-c', code], text=True, capture_output=True,
                            env=dict(os.environ, TRITON_INTERPRET=interpret))
    assert result.returncode == 0, result.stdout + result.stderr
