"""Reference implementations (plain functions of Shadow inputs)."""
from .activations import geglu_tanh, geglu_tanh_bwd, gelu_tanh_composed, swiglu, swiglu_bwd
from .attention import attention, causal_mask, softmax
from .linear import gemm, mxfp4_gemm, nvfp4_gemm, scaled_gemm, scaled_gemm_fp8
from .losses import cross_entropy
from .norms import layernorm, rmsnorm, rmsnorm_fp8_quant
from .rope import rope
