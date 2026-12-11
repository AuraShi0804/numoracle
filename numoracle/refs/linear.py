"""GEMM references: bf16 GEMM, scaled FP8 GEMM, NVFP4 / MXFP4 GEMM (accuracy mode: reference = unquantized math)."""
from .. import shadow as no
from ..quant import quant_fp8, quant_mxfp4, quant_nvfp4


def gemm(A, B, acc="fp32", out="bf16", chunk=None, chunk_out=None):
    """C = A @ B, accumulation in acc, one rounding to out (bf16/fp16 in, fp32 acc, bf16 out)."""
    return no.matmul(A, B, acc=acc, out=out, chunk=chunk, chunk_out=chunk_out)


def scaled_gemm(A, B, s, acc="fp32", out="bf16"):
    """Per-column dequant scale applied after accumulation in fp32: C = (A @ B) * s, then out."""
    return no.cast(no.mul(no.matmul(A, B, acc=acc, out="fp32"), s, out="fp32"), out)


def scaled_gemm_fp8(A, W, granularity="tensor", quantize=True, acc="fp32", out="bf16"):
    """FP8 E4M3 GEMM C = A @ W^T with dynamic scales (granularity 'tensor' or 'row': per-token for A, per-channel for W).
    quantize=True: accuracy mode, A and W are the unquantized operands. quantize=False: A and W are the dequantized
    operands (exact inputs, parity with the codes). Kernel: fp32 accumulation of code products, then two fp32 roundings
    (x sa, x sb), then out."""
    if quantize:
        A = quant_fp8(A, "e4m3", granularity, out=None)
        W = quant_fp8(W, "e4m3", granularity, out=None)
    C = no.matmul(A, no.transpose(W, -1, -2), acc=acc, out="fp32")     # accumulation, rounding of x sa
    return no.cast(no.cast(C, "fp32"), out)                             # rounding of x sb, output cast


def nvfp4_gemm(A, W, acc="fp32", out="bf16"):
    """NVFP4 GEMM C = A @ W^T: both operands quantized (block 16, E4M3 block scale, fp32 global), dequantized in fp32,
    fp32 accumulation, out."""
    return no.matmul(quant_nvfp4(A, out="fp32"), no.transpose(quant_nvfp4(W, out="fp32"), -1, -2), acc=acc, out=out)


def mxfp4_gemm(A, W, acc="fp32", out="bf16"):
    """MXFP4 GEMM C = A @ W^T: block 32, E8M0 scales (dequantization is exact), fp32 accumulation, out."""
    return no.matmul(quant_mxfp4(A, out=None), no.transpose(quant_mxfp4(W, out=None), -1, -2), acc=acc, out=out)
