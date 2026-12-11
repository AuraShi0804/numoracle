"""numoracle demo (CPU only): a correct bf16 RMSNorm passes, a truncating store fails.

For comparison, torch.testing.assert_close with its default bf16 tolerances accepts both.

Run from the repository root:  python examples/rmsnorm_demo.py
"""
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # run from a checkout without installing

import numoracle.shadow as no
from numoracle import check_kernel, refs
from numoracle import formats as fm

torch.manual_seed(0)
X = torch.randn(64, 4096).bfloat16()
W = (1 + 0.1 * torch.randn(4096)).bfloat16()
EPS = 1e-6


def rmsnorm_pre_store(X, W, eps):
    """What an RMSNorm kernel computes before its final bf16 store: fp32 math, any reduction order."""
    x = X.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * W.float()


kernels = {
    "correct kernel": rmsnorm_pre_store(X, W, EPS).bfloat16(),                    # store rounds to nearest
    "truncating store": fm.rz(rmsnorm_pre_store(X, W, EPS).double(), "bf16"),      # store rounds toward zero (bug)
}

torch_ref = rmsnorm_pre_store(X, W, EPS).bfloat16()   # a PyTorch reference in the kernel's dtype

for name, out in kernels.items():
    # Reference + precision plan: fp32 intermediates and accumulation, one bf16 store at the end.
    ref = refs.rmsnorm(no.shadow(X), no.shadow(W), eps=EPS, acc="fp32", out="bf16")
    report = check_kernel({"Y": (out.double(), ref)}, delta=1e-6)
    checks = report["outputs"]["Y"]["certified"]["details"]["checks"]
    summary = ", ".join(f"{c['check']}={c['verdict']}" for c in checks)
    try:
        torch.testing.assert_close(out.bfloat16(), torch_ref)       # default bf16 rtol=1.6e-2, atol=1e-5
        fixed = "pass"
    except AssertionError:
        fixed = "fail"
    print(f"{name:17s} numoracle: {report['verdict']:4s} ({summary});  assert_close: {fixed}")
