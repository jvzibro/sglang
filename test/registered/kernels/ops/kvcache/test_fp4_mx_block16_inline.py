import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.fp4_mx_block16 import (
    dequantize_fp4_mx_block16_value,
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
