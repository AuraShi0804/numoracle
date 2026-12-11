"""numoracle: automatic error-bound test oracles for low-precision kernels."""
from . import formats, quant, refs
from .check import check, check_kernel, check_flips, check_max, check_moment, check_quantized, check_rounded, format_report
from .quant import quant_fp8, quant_mxfp4, quant_nvfp4
from . import shadow
from .shadow import CFG, DELTA, Shadow, cast, math_profile, options

