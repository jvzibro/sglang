import sys

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.fp4_mx_block16 import (
    dequantize_fp4_mx_block16_value,
    load_fp4_mx_block16_tile,
)
from sglang.srt.layers.quantization.kvfp4_tensor import FP4MXBlock16KVQuantizeUtil
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@triton.jit
def _probe_kernel(packed, scales, out):
    offsets = tl.arange(0, 16)
    byte = tl.load(packed + offsets // 2)
    scale_exp = tl.load(scales + offsets // 16)
    code = tl.where(offsets % 2 == 0, byte & 0x0F, (byte >> 4) & 0x0F)
    value = dequantize_fp4_mx_block16_value(code, scale_exp)
    tl.store(out + offsets, value)


@pytest.mark.parametrize("scale_exponent", [120, 127, 130, 140])
def test_fp4_inline_decode_matches_eager_oracle(scale_exponent):
    nibbles = torch.arange(16, dtype=torch.uint8, device="cuda")
    packed = (nibbles[1::2] << 4) | nibbles[::2]
    scales = torch.full((1, 1), scale_exponent, dtype=torch.uint8, device="cuda")
    expected = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
        packed.view(1, 1, 8), scales
    )
    actual = torch.empty(16, dtype=torch.bfloat16, device="cuda")
    _probe_kernel[(1,)](packed, scales, actual)
    torch.testing.assert_close(actual, expected.view(16), rtol=0, atol=0)


@triton.jit
def _packed_tile_probe(
    payload,
    scales,
    indices,
    valid,
    out,
    num_slots,
    transposed: tl.constexpr,
    aligned: tl.constexpr,
):
    indices = tl.load(indices + tl.arange(0, 16))
    valid = tl.load(valid + tl.arange(0, 16))
    values = load_fp4_mx_block16_tile(
        payload,
        scales,
        indices,
        valid,
        1,
        128,
        64,
        16,
        8,
        BLOCK_N=16,
        LOGICAL_DIM=128,
        TRANSPOSED=transposed,
        ALIGNED_LOAD=aligned,
    )
    if transposed:
        offsets = tl.arange(0, 128)[:, None] * num_slots + indices[None, :]
        mask = valid[None, :]
    else:
        offsets = indices[:, None] * 128 + tl.arange(0, 128)[None, :]
        mask = valid[:, None]
    tl.store(out + offsets, values, mask=mask)


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("aligned", [False, True])
def test_fp4_mx_packed_tiles_match_eager(transposed, aligned):
    slots = 256
    nibbles = torch.arange(16, dtype=torch.uint8, device="cuda")
    packed_row = (nibbles[1::2] << 4) | nibbles[::2]
    payload = (
        packed_row.view(1, 1, 1, 8)
        .repeat(slots, 2, 1, 8)
        .contiguous()
        .view(slots, 2, 64)
    )
    # Change both nibbles on head 1 while retaining signed zero codes.
    payload[:, 1, :] ^= 0x11
    scales = torch.arange(slots, dtype=torch.uint8, device="cuda").view(slots, 1, 1)
    scales = scales.repeat(1, 2, 8).contiguous().view(slots, 16)
    scales[:, 8:] = torch.flip(scales[:, :8], dims=(0,))
    expected = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
        payload, scales, dtype=torch.bfloat16
    )[:, 1, :]
    token_ids = torch.arange(slots, device="cuda", dtype=torch.int32)
    actual = torch.empty(
        (128, slots) if transposed else (slots, 128),
        dtype=torch.bfloat16,
        device="cuda",
    )
    for start in range(0, slots, 16):
        valid = torch.ones((16,), dtype=torch.bool, device="cuda")
        _packed_tile_probe[(1,)](
            payload,
            scales,
            token_ids[start : start + 16],
            valid,
            actual,
            slots,
            transposed=transposed,
            aligned=aligned,
        )
    reference = expected.t().contiguous() if transposed else expected
    expected_nan = torch.isnan(reference)
    assert torch.equal(torch.isnan(actual), expected_nan)
    assert int(expected_nan.sum()) == 2 * int((scales[:, 8:] == 255).sum())
    non_nan = ~expected_nan.cpu()
    actual_bits = actual.view(torch.int16).cpu()
    reference_bits = reference.view(torch.int16).cpu()
    assert torch.equal(actual_bits[non_nan], reference_bits[non_nan])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
