"""Stand-ins for libdevice functions under TRITON_INTERPRET=1 (CPU dry runs only; GPU runs use libdevice)."""
import triton
import triton.language as tl


@triton.jit
def rsqrt(x):
    return tl.rsqrt(x)


@triton.jit
def tanh(x):
    # Taylor series near 0 (no cancellation), 2 sigmoid(2x) - 1 elsewhere
    x2 = x * x
    small = x * (1.0 + x2 * (-1.0 / 3 + x2 * (2.0 / 15 + x2 * (-17.0 / 315 + x2 * (62.0 / 2835)))))
    return tl.where(tl.abs(x) < 0.3, small, 2 * tl.sigmoid(2 * x) - 1)


def patch_interpreter():
    """Make the CPU interpreter round like the GPU: fp32 -> bf16 casts and stores use RN-even (the interpreter
    truncates), and bf16 arithmetic is done in fp32 and rounded back with RN-even (the interpreter would operate on
    the raw uint16 bit patterns)."""
    import numpy as np
    from triton.runtime import interpreter as I

    B = I.InterpreterBuilder
    if getattr(B, "_numoracle_patched", False):
        return
    orig_cast, orig_bin, orig_un = B.cast_impl, B.binary_op, B.unary_op

    def to_f32(h):
        return I._convert_float(h.data, tl.bfloat16, tl.float32, None).view(np.float32)

    def to_bf16(a):
        # fp32 -> bf16 RN-even on the bit pattern (the interpreter's own RTNE path mishandles mantissa carries)
        bits = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
        nan = np.isnan(np.ascontiguousarray(a, dtype=np.float32))
        r = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        r = np.where(nan, (bits >> 16) | 0x40, r)
        return r.astype(np.uint16)

    def cast_impl(self, src, dst_type):
        if src.dtype.scalar == tl.float32 and dst_type.scalar == tl.bfloat16:
            return I.TensorHandle(to_bf16(src.data).reshape(np.shape(src.data)), tl.bfloat16)
        return orig_cast(self, src, dst_type)

    def binary_op(self, lhs, rhs, op):
        if lhs.dtype.scalar == tl.bfloat16 and rhs.dtype.scalar == tl.bfloat16:
            out = op(to_f32(lhs), to_f32(rhs))
            if out.dtype == np.bool_:
                return I.TensorHandle(out, tl.int1)
            return I.TensorHandle(to_bf16(out).reshape(np.shape(out)), tl.bfloat16)
        return orig_bin(self, lhs, rhs, op)

    def unary_op(self, arg, op):
        if arg.dtype.scalar == tl.bfloat16:
            out = op(to_f32(arg))
            return I.TensorHandle(to_bf16(out).reshape(np.shape(out)), tl.bfloat16)
        return orig_un(self, arg, op)

    orig_dot = B.create_dot

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        if a.dtype.scalar == tl.bfloat16 or b.dtype.scalar == tl.bfloat16:
            af = to_f32(a) if a.dtype.scalar == tl.bfloat16 else a.data
            bf = to_f32(b) if b.dtype.scalar == tl.bfloat16 else b.data
            return I.TensorHandle(np.matmul(af.reshape(a.data.shape), bf.reshape(b.data.shape), dtype=d.data.dtype) + d.data,
                                  d.dtype.scalar)
        return orig_dot(self, a, b, d, input_precision, max_num_imprecise_acc)

    B.cast_impl, B.binary_op, B.unary_op, B.create_dot = cast_impl, binary_op, unary_op, create_dot
    B._numoracle_patched = True
