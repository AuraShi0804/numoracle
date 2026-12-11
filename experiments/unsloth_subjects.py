"""Pinned Unsloth eager forward/backward subjects for the common mutation harness.

Reuse Liger's input families, torch references and RoPE precision plan. Other adapters
compose the existing numoracle primitives to match Unsloth's actual cast/order choices;
they do not change any propagation rule. GEGLU uses the tanh variant, RMSNorm Llama mode
with frozen weights, and cross entropy uses vocabularies within the single-block path.
"""
from pathlib import Path
import re

import torch
import torch.nn.functional as F

import numoracle.shadow as no
from numoracle import refs as R
from experiments import liger_subjects as LS
from experiments import unsloth_loader as UL

OPS = tuple(UL.FILES)
SHAPES = {op: LS.SHAPES['rms_norm' if op == 'rms_layernorm' else op] for op in OPS}
SHAPES = dict(SHAPES, cross_entropy=[(128, 4096), (65, 1000), (8, 32000), (5, 12345)])
FAST, ACC = LS.FAST, LS.ACC
EPS = LS.EPS_RMS


def make_inputs(op, shape, dt, seed, kind, device):
    return LS.make_inputs('rms_norm' if op == 'rms_layernorm' else op, shape, dt, seed, kind, device)


def torch_ref(op, inp):
    if op == 'rms_layernorm':
        ref = LS.torch_ref('rms_norm', inp)
        return {k: ref[k] for k in ('Y', 'dX')}
    if op == 'cross_entropy':
        x = inp['X'].clone().requires_grad_(True)
        loss = F.cross_entropy(x.float(), inp['target'], reduction=inp.get('reduction', 'mean'))
        loss.backward(torch.ones_like(loss))
        return dict(loss=loss.detach().reshape(-1), grad=x.grad)
    ref = LS.torch_ref(op, inp)
    if op in ('swiglu', 'geglu'):
        ref['c_recomputed'] = ref['c']
    return ref


def ref_rms_layernorm(inp):
    dt, n = LS._fmt(inp['X'].dtype), inp['X'].shape[-1]
    x, w, dy = (no.shadow(inp[k]) for k in ('X', 'W', 'dY'))
    var = no.div(no.sum(no.mul(x, x, 'fp32'), -1, keepdim=True, out=None), float(n), 'fp32', lib=FAST)
    r = no.rsqrt(no.add(var, LS.f32(EPS), 'fp32'), 'fp32', lib=FAST)
    normed = no.mul(x, r, 'fp32')
    y = no.mul(no.cast(normed, dt), w, dt)
    dyw = no.mul(dy, w, 'fp32')
    rowsum = no.sum(no.mul(dyw, normed, 'fp32'), -1, keepdim=True, out=None)
    bracket = no.sub(no.mul(float(n), dyw, 'fp32'), no.mul(normed, rowsum, 'fp32'), 'fp32')
    dx = no.cast(no.mul(no.div(r, float(n), 'fp32', lib=FAST), bracket, 'fp32'), dt)
    return dict(Y=y, dX=dx)


def ref_swiglu(inp):
    dt = LS._fmt(inp['a'].dtype)
    a, b, dc = (no.shadow(inp[k]) for k in ('a', 'b', 'dc'))
    sig = no.sigmoid(a, 'fp32', lib=FAST)
    f = no.cast(no.mul(a, sig, 'fp32'), dt)
    c = no.mul(f, b, dt)
    db = no.mul(dc, f, dt)
    dg = no.mul(dc, b, dt)  # Upstream deliberately rounds this product in the input dtype.
    inner = no.add(1., no.mul(a, no.sub(1., sig, 'fp32'), 'fp32'), 'fp32')
    da = no.cast(no.mul(no.mul(dg, sig, 'fp32'), inner, 'fp32'), dt)
    return dict(c=c, c_recomputed=c, da=da, db=db)


def ref_geglu(inp):
    dt = LS._fmt(inp['a'].dtype)
    x, up, dc = (no.shadow(inp[k]) for k in ('a', 'b', 'dc'))
    s, k = LS.C0, LS.C1
    # Forward: s*x*(1 + k*x*x); backward: a=s*x; b=a*k*x*x; T=1+tanh(a+b).
    arg = no.mul(no.mul(s, x, 'fp32'),
                 no.add(1., no.mul(no.mul(k, x, 'fp32'), x, 'fp32'), 'fp32'), 'fp32')
    f = no.mul(no.mul(.5, x, 'fp32'), no.add(no.tanh(arg, 'fp32', lib=ACC), 1., 'fp32'), 'fp32')
    c = no.mul(no.cast(f, dt), up, dt)
    a = no.mul(s, x, 'fp32')
    b = no.mul(no.mul(no.mul(a, k, 'fp32'), x, 'fp32'), x, 'fp32')
    t = no.add(1., no.tanh(no.add(a, b, 'fp32'), 'fp32', lib=ACC), 'fp32')
    t2 = no.mul(.5, t, 'fp32')
    q2 = no.mul(no.mul(no.mul(-1., t2, out=None), no.sub(t, 2., 'fp32'), 'fp32'),
                no.add(a, no.mul(3., b, 'fp32'), 'fp32'), 'fp32')
    derivative = no.add(t2, q2, 'fp32')
    fb = no.cast(no.mul(t2, x, 'fp32'), dt)
    da = no.cast(no.mul(no.mul(dc, up, dt), derivative, 'fp32'), dt)
    return dict(c=c, c_recomputed=no.mul(fb, up, dt), da=da, db=no.mul(dc, fb, dt))


def ref_cross_entropy(inp):
    x = no.shadow(inp['X'])
    targets, n = inp['target'], x.shape[0]
    dt, reduction = LS._fmt(inp['X'].dtype), inp.get('reduction', 'mean')
    if reduction not in ('mean', 'none') or x.shape[-1] > 65536:
        raise ValueError('Unsloth study requires mean/none and single-block vocab <= 65536')
    with no.options(profile=FAST):
        # Existing generic loss reference matches the upstream row-loss computation.
        row_loss = R.cross_entropy(x, targets, acc='fp32', out='fp32', reduction='none')
        m = no.shadow(x.v.amax(-1, keepdim=True))
        exp = no.exp(no.sub(x, m, 'fp32'), 'fp32', lib=FAST)
        lse = no.add(m, no.log(no.sum(exp, -1, keepdim=True, out=None), 'fp32', lib=FAST), 'fp32')
        # Unlike Liger, Unsloth recomputes exp(x-lse) from the saved fp32 lse.
        p = no.exp(no.sub(x, lse, 'fp32'), 'fp32', lib=FAST)
        mask = torch.zeros_like(x.v, dtype=torch.bool)
        mask[torch.arange(n, device=x.v.device), targets] = True
        g = no.where(mask, no.sub(p, 1., 'fp32'), p)
        if reduction == 'mean':
            # The public Python wrapper sums fp32 losses, then uses RN Torch division.
            loss = no.reshape(no.div(no.sum(row_loss, 0, out='fp32'), float(n), 'fp32', lib=ACC), (1,))
            scale = no.div(no.const(1.), float(n), 'fp32', lib=ACC)
        else:
            loss, scale = row_loss, no.const(1.)
        grad = no.cast(no.mul(scale, g, 'fp32'), dt)
    return dict(loss=loss, grad=grad)


REFS = dict(rms_layernorm=ref_rms_layernorm, swiglu=ref_swiglu, geglu=ref_geglu,
            rope=LS.ref_rope, cross_entropy=ref_cross_entropy)


def run_kernel(mod, op, inp):
    if op == 'rms_layernorm':
        x, dy = inp['X'].clone(), inp['dY'].clone()
        y, r = mod._rms_forward(x, inp['W'], EPS, False, mod._eager_kernel)
        mod._rms_backward(dy, dy, x, inp['W'], r, EPS, False, mod._eager_kernel)
        return dict(Y=y, dX=dy)  # Unsloth does not return a frozen-weight gradient.
    if op in ('swiglu', 'geglu'):
        a, b, dc = (inp[k].clone() for k in ('a', 'b', 'dc'))
        if op == 'swiglu':
            c = mod.swiglu_fg_kernel(a.unsqueeze(0), b.unsqueeze(0)).squeeze(0)
            hb, db, da = mod.swiglu_DWf_DW_dfg_kernel(dc, a, b)
        else:
            c = mod.geglu_approx_forward_kernel(a.unsqueeze(0), b.unsqueeze(0)).squeeze(0)
            hb, db, da = mod.geglu_approx_backward_kernel(dc, a, b)
        return dict(c=c, c_recomputed=hb, da=da, db=db)
    if op == 'cross_entropy':
        x = inp['X'].clone().requires_grad_(True)
        losses = mod.Fast_CrossEntropyLoss.apply(x, inp['target'], 0., 0.)
        loss = losses.sum()/x.shape[0] if inp.get('reduction', 'mean') == 'mean' else losses
        loss.backward(torch.ones_like(loss))
        return dict(loss=loss.detach().reshape(-1), grad=x.grad)
    if op == 'rope':
        result = {}
        for name in ('q', 'k', 'dq', 'dk'):
            x = inp[name].transpose(1, 2).contiguous().clone()
            batch, seq, heads, dim = x.shape
            rows = x.view(batch*seq, heads*dim)
            mod._rope_rows(rows, inp['cos'].squeeze(0), inp['sin'].squeeze(0), seq, heads, dim,
                           name.startswith('d'), mod._eager_kernel)
            result[name] = rows.view(batch, seq, heads, dim).transpose(1, 2)
        return result
    raise ValueError(op)


def mutation_config(op):
    pointers = dict(rms_layernorm='X', rope='Q', swiglu='e', geglu='e', cross_entropy='logits_ptr')
    launches = dict(rms_layernorm=['wrap(fx)[', 'wrap(_rms_layernorm_backward)['],
                    rope=['wrap(_rope_embedding)['], swiglu=['_fg_kernel[', '_DWf_DW_dfg_kernel['],
                    geglu=['_approx_forward_kernel[', '_approx_backward_kernel['],
                    cross_entropy=['_cross_entropy_forward[', '_cross_entropy_backward['])
    return dict(kernels=UL.KERNELS[op], launch=launches[op], in_ptr=pointers[op], flexible_launch_spacing=True,
                limit_names={'n_cols', 'n_elements', 'VOCAB_SIZE', 'half_head_dim'},
                scale_names={'inv_var', 's'}, m3_loop_cast=True,
                disabled_body=re.compile(r'^(GEMMA|DO_SOFTCAPPING|DO_LOGIT_SCALING|LONG_INDEXING)$'),
                disabled_else=re.compile(r'^label_idx != -100$'),
                fp32_ptrs={k: r'logsumexp_ptr|loss_ptr|^r$' for k in UL.KERNELS[op]},
                skip_target=r'^half_head_dim$|^n_(rows|cols|elements|heads)$',
                equiv_skip=r'row_position|head_start|head_end|col_offsets|row_idx|n_cols|BLOCK_SIZE|offsets|n_elements')


# Literal upstream assertions, per output. No tolerance is invented for missing tests.
# CE mean: tests/test_cross_entropy_input_layout.py; RoPE: fp32 formula check only.
def library_tolerances():
    rms = {'Y': (1e-3, 1e-2, 'tests/test_rmsnorm_gradient_layout.py:46', 'torch', 'ref'),
           'dX': (1e-2, 2e-2, 'tests/test_rmsnorm_gradient_layout.py:47', 'torch', 'ref')}
    ce = {'loss': (1e-5, 1e-5, 'tests/test_cross_entropy_input_layout.py:54', 'torch', 'ref'),
          'grad': (1e-5, 2e-3, 'tests/test_cross_entropy_input_layout.py:55', 'torch', 'ref')}
    rope = {'q': (1e-5, 1e-5, 'tests/test_rms_rope_compile.py:221', 'torch', 'ref')}
    return dict(rms_layernorm={dt: dict(rms) for dt in LS.DTYPES},
                cross_entropy={dt: dict(ce) for dt in LS.DTYPES}, rope={'fp32': rope}, swiglu={}, geglu={})


def check_library_tolerances(root):
    problems = []
    for table in library_tolerances().values():
        for outputs in table.values():
            for atol, rtol, source, *_ in outputs.values():
                path, line = source.rsplit(':', 1)
                text = (Path(root)/path).read_text().splitlines()[int(line)-1]
                vals = {k: float(v) for k, v in re.findall(r'(atol|rtol)\s*=\s*([\d.eE+-]+)', text)}
                if vals != dict(atol=atol, rtol=rtol):
                    problems.append(f'{source}: expected atol={atol}, rtol={rtol}; got {text.strip()}')
    return sorted(set(problems))


class Unsloth:
    name = 'unsloth'
    title = 'T8: mutation testing of Unsloth eager Triton kernels'
    ops, kinds, shapes, degen_ops = OPS, LS.KINDS, SHAPES, ('rms_layernorm',)
    config = ('RMSNorm Llama mode, eps=1e-6, frozen W; GEGLU tanh; SwiGLU/GEGLU include recomputed forward; '
              'RoPE non-indexed, input-dtype cos/sin; CE mean/none, no ignored labels/scaling/softcap, vocab<=65536')
    profiles = 'tl sigmoid/exp/log/div/rsqrt = triton_fast; libdevice tanh = accurate; Torch mean division = RN'
    notes = ['GPU calibration and full G4/A100 results remain mandatory; CPU interpreter is a dataflow check.',
             'Library tolerance coverage is per output. SwiGLU/GEGLU are n/a; CE none is n/a; RoPE only fp32 q is tested.',
             'CPU interpreter uses the existing bf16 RN fixes and tanh stand-in, never on GPU.',
             'Historical real-bug experiments are separate; this study mutates the pinned current kernels.']

    def __init__(self, args):
        self.root = UL.ensure_checkout(getattr(args, 'unsloth_dir', UL.DEFAULT_ROOT))
        problems = check_library_tolerances(self.root)
        if problems:
            raise RuntimeError('; '.join(problems))

    def commits(self):
        return {'Unsloth': UL.UNSLOTH_SHA}

    def lib_tol(self):
        return library_tolerances()

    def lib_tol_for_config(self, op, dt, shape, config):
        if op == 'cross_entropy' and config == 'none':
            return None
        return self.lib_tol().get(op, {}).get(dt)

    def lib_tol_doc(self):
        return {op: dict(reference='Torch formula used by the cited upstream test',
                         note=('CE table applies to mean only; unreduced loss is n/a.' if op == 'cross_entropy' else
                               'Only outputs/dtypes explicitly listed in the table have a library baseline.')) for op in OPS}

    def mutants(self, op, cap):
        from experiments.mutations import generate
        return generate(op, UL.read_source(self.root, op), cap=cap, cfg=mutation_config(op))

    def load(self, op, m):
        return UL.load_op(self.root, op, None if m is None else m.source, None if m is None else m.name)

    make_inputs = staticmethod(make_inputs)
    run_kernel = staticmethod(run_kernel)
    torch_ref = staticmethod(torch_ref)

    def numoracle_ref(self, op, inp):
        return REFS[op](inp)

    def configurations(self, op):
        return ('mean', 'none') if op == 'cross_entropy' else ('default',)

    def configure_inputs(self, op, inp, config):
        if op == 'cross_entropy':
            inp['reduction'] = config

    def reduction_length(self, op, shape):
        return shape[-1] if op in ('rms_layernorm', 'cross_entropy') else 1
