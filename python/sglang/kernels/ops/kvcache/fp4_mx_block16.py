"""Device-side decoding for the ``fp4_mx_block16`` KV-cache recipe."""

import triton
import triton.language as tl


@triton.jit
def dequantize_fp4_mx_block16_value(code, scale_exp):
    """Decode one E2M1 nibble and apply its containing block's UE8M0 scale.

    This follows ``FP4MXBlock16KVQuantizeUtil.batched_dequantize`` exactly:
    E2M1 magnitudes are selected exactly in FP32, signed, multiplied by
    ``exp2(scale_exp - 127)`` and converted to BF16. No approximate FP4 dot is
    involved; attention consumes the same BF16 values as the eager reader.
    """
    magnitude_idx = (code & 0x07).to(tl.float32)
    magnitude = tl.where(
        magnitude_idx < 4.0,
        magnitude_idx * 0.5,
        tl.where(
            magnitude_idx < 6.0,
            magnitude_idx - 2.0,
            magnitude_idx * 2.0 - 8.0,
        ),
    )
    negative = (code & 0x08) != 0
    signed = tl.where(negative, -magnitude, magnitude)
    scale = tl.exp2(scale_exp.to(tl.float32) - 127.0)
    return (signed * scale).to(tl.bfloat16)
