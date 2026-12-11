"""Configuration tests against float64 autograd, independent of the rounding model."""
import pytest
import torch
import torch.nn.functional as F

from experiments.liger_subjects import make_inputs, ref_cross_entropy, torch_ref


@pytest.mark.parametrize('dtype', ['bf16', 'fp16', 'fp32'])
@pytest.mark.parametrize('reduction', ['mean', 'none'])
def test_cross_entropy_configuration_matches_exact_math(dtype, reduction):
    inp = make_inputs('cross_entropy', (65, 127), dtype, 42, 'gauss', 'cpu')
    inp['reduction'] = reduction
    refs = ref_cross_entropy(inp)
    x = inp['X'].double().requires_grad_(True)
    loss = F.cross_entropy(x, inp['target'], reduction=reduction)
    loss.backward(torch.ones_like(loss))
    torch.testing.assert_close(refs['loss'].v, loss.detach().reshape(-1), atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(refs['grad'].v, x.grad, atol=1e-14, rtol=1e-14)
    actual = torch_ref('cross_entropy', inp)
    assert actual['loss'].shape == ((65,) if reduction == 'none' else (1,))
    assert actual['grad'].shape == x.shape
