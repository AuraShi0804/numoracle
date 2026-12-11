# numoracle

Sound test oracles for low-precision GPU kernels.

Kernel tests usually compare a kernel's output with a reference under a hand-picked tolerance
(`atol`, `rtol`). The error a *correct* low-precision kernel may make depends on the input, the
number formats and the kernel's precision plan, so a fixed tolerance either rejects correct kernels
or accepts subtle bugs. numoracle replaces the fixed tolerance with an error bound computed for every
output element:

* You write the reference as a short PyTorch-like program annotated with the kernel's
  **precision plan**: which values are stored in bf16/fp16, which sums accumulate in fp32, which math
  functions and quantizers (FP8, MXFP4, NVFP4) are used. The order of reductions is left free.
* numoracle runs the reference in float64 and propagates an error model alongside every value.
  Independent rounding errors combine in quadrature; errors shared through broadcasting combine
  coherently.
* Two checks decide pass/fail: a **bound check** `|o - v| <= B` per element, and a
  **rounding-interval check** that catches faulty final stores (for example truncation instead of
  round-to-nearest).

Under a stated rounding model, a correct kernel call fails with probability at most `delta`
(default `1e-6`). This code accompanies the ECE 661 (Duke University, Fall 2026) final project
report *Beyond atol and rtol: Sound Test Oracles for Low-Precision GPU Kernels*.

## Quick start (CPU)

```bash
pip install -r requirements.txt
python examples/rmsnorm_demo.py
```

Expected output: the correct bf16 RMSNorm passes, the kernel whose final store truncates fails,
while `torch.testing.assert_close` with its default bf16 tolerances accepts both.

```
correct kernel    numoracle: pass (check_max=pass, check_rounded=pass);  assert_close: pass
truncating store  numoracle: fail (check_max=fail, check_rounded=fail);  assert_close: pass
```

## Writing a reference

```python
import numoracle.shadow as no
from numoracle import check_kernel

def ref_rms_norm(X, W, eps, dt="bf16"):
    x, w = no.shadow(X), no.shadow(W)                    # inputs are taken as exact
    ms = no.mean(no.mul(x, x, out="fp32"), -1, keepdim=True, acc="fp32", out="fp32")
    r = no.rsqrt(no.add(ms, eps, out="fp32"), out="fp32")
    return no.cast(no.mul(no.mul(x, r, out="fp32"), w, out="fp32"), dt)   # one final bf16 store

Y = my_rms_norm_kernel(X, W, eps)                        # kernel under test
report = check_kernel({"Y": (Y.double(), ref_rms_norm(X, W, eps))}, delta=1e-6)
print(report["verdict"])                                 # "pass" or "fail"
```

Each operation names the format it rounds to (`out=`) and, for reductions, the accumulation
format (`acc=`). Ready-made references live in `numoracle/refs/`: GEMM (bf16/fp16, FP8, MXFP4,
NVFP4), RMSNorm, LayerNorm, fused RMSNorm + FP8 quantization, softmax, attention, GEGLU/SwiGLU
(forward and backward), cross-entropy and rotary embeddings.

## Repository layout

| Path | Contents |
|---|---|
| `numoracle/` | the library: number formats, the shadow error calculus (`shadow.py`), quantizers, checks (`check.py`) and references (`refs/`) |
| `examples/` | the CPU demo above |
| `experiments/` | the evaluation harness: kernel subjects from Liger-Kernel, Unsloth and vLLM (downloaded at pinned commits), mutation operators, baseline oracles, tuned tolerances, historical bug replays, shifted inputs, ablations and cost measurements |
| `tests/` | CPU test suite |
| `mine.py`, `oracle.py` | tolerance-mining script for kernel-library test histories, and the first oracle prototype |

## Running the tests and experiments

```bash
pip install -r requirements-dev.txt
python -m pytest -q -m "not slow"
```

The tests run on CPU (about 11 minutes on two cores). The GPU campaigns need an NVIDIA GPU with
the versions in `requirements-gpu.txt` (we used an RTX PRO 6000 Blackwell and an A100), for example:

```bash
pip install -r requirements-gpu.txt
python -m experiments.step0                                   # per-GPU calibration (< 1 min)
python -m experiments.mutation --subjects liger,unsloth,vllm_ssd --out results/
python -m experiments.historical.cli --out results/historical
```

## Assumptions

The guarantee holds under four stated assumptions: (A1) each rounding error is bounded by half a
unit in the last place and has mean zero given earlier errors (the probabilistic rounding model of
Higham and Mary); (A2) math-library calls and hardware accumulators stay within their calibrated
profiles; (A3) values stay finite and inside function domains, otherwise the element is reported
as inconclusive; (A4) the float64 evaluation of the bound is accurate up to a small slack. A
fixed-input mode (`check(..., fixed_inputs=True)`) drops the mean-zero part of A1 at a cost in
sensitivity.

## Third-party code

`experiments/historical/frozen_sources.zip` contains source snapshots of
[Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (BSD 2-Clause License, Copyright 2024
LinkedIn Corporation) and [Unsloth](https://github.com/unslothai/unsloth) (Apache License 2.0)
from before and after the bug fixes that the historical experiments replay. Each snapshot keeps its
original `LICENSE` file and is distributed under that license, not under this repository's license.

## License

MIT, see [LICENSE](LICENSE), except for the third-party files listed above.
