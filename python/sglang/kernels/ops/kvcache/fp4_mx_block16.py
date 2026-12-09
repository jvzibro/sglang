"""Device-side decoding for the ``fp4_mx_block16`` KV-cache recipe."""

import torch
import triton
import triton.language as tl


def has_canonical_fp4_mx_layout(k, v, k_scales, v_scales) -> bool:
    """Recognize the packed payload and flattened UE8M0 rows this reader uses."""
    for payload, scales in ((k, k_scales), (v, v_scales)):
        if (
            not isinstance(payload, torch.Tensor)
            or not isinstance(scales, torch.Tensor)
            or payload.dtype != torch.uint8
            or payload.dim() not in (3, 4)
            or not payload.is_contiguous()
            or payload.shape[-1] % 8 != 0
            or payload.shape[-1] <= 0
            or scales.dtype != torch.uint8
            or scales.dim() != 2
            or not scales.is_contiguous()
        ):
            return False
        expected_columns = payload.shape[-2] * (payload.shape[-1] * 2 // 16)
        slots = payload.shape[0] * (payload.shape[1] if payload.dim() == 4 else 1)
        if scales.shape != (slots, expected_columns):
            return False
    return True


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


@triton.jit
def load_fp4_mx_block16_tile(
    payload,
    scales,
    token_indices,
    valid_tokens,
    cur_kv_head,
    stride_buf_slot,
    stride_buf_head,
    stride_scale_slot,
    stride_scale_head,
    BLOCK_N: tl.constexpr,
    LOGICAL_DIM: tl.constexpr,
    TRANSPOSED: tl.constexpr = False,
    ALIGNED_LOAD: tl.constexpr = False,
):
    """Read one page-1, contiguous packed tile using the original fp32 decoder.

    The token indices and masks are values loaded by the attention kernel, not
    pointers. Each packed tile has ``LOGICAL_DIM / 2`` bytes and one scale per
    logical block of 16. The low/high nibbles and scaling are deliberately
    evaluated with the original helper, rather than substituting BF16 scale
    arithmetic for the old eager fp32 arithmetic.
    """
    indices64 = token_indices.to(tl.int64)
    head64 = tl.cast(cur_kv_head, tl.int64)
    row_payload = indices64 * stride_buf_slot + head64 * stride_buf_head
    row_scale = indices64 * stride_scale_slot + head64 * stride_scale_head
    offs_byte = tl.arange(0, LOGICAL_DIM // 2)
    offs_scale = tl.arange(0, LOGICAL_DIM // 16)
    if ALIGNED_LOAD:
        row_payload = tl.multiple_of(row_payload, 16)
        row_scale = tl.multiple_of(row_scale, 8)
        offs_byte = tl.max_contiguous(
            tl.multiple_of(offs_byte, LOGICAL_DIM // 2), LOGICAL_DIM // 2
        )
        offs_scale = tl.max_contiguous(
            tl.multiple_of(offs_scale, LOGICAL_DIM // 16), LOGICAL_DIM // 16
        )
    payload_tile = tl.load(
        payload + row_payload[:, None] + offs_byte[None, :],
        mask=valid_tokens[:, None],
        other=0,
    )
    scale_tile = tl.load(
        scales + row_scale[:, None] + offs_scale[None, :],
        mask=valid_tokens[:, None],
        other=127,
    )
    payload_tile = tl.reshape(payload_tile, (BLOCK_N, LOGICAL_DIM // 16, 8))
    scale_tile = tl.reshape(scale_tile, (BLOCK_N, LOGICAL_DIM // 16, 1))
    lo = dequantize_fp4_mx_block16_value(payload_tile & 0x0F, scale_tile)
    hi = dequantize_fp4_mx_block16_value((payload_tile >> 4) & 0x0F, scale_tile)
    values = tl.reshape(tl.interleave(lo, hi), (BLOCK_N, LOGICAL_DIM))
    if TRANSPOSED:  # Grouped-attention K; grouped V keeps the token-major shape.
        values = tl.trans(values)
    return values
