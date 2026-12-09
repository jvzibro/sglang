import sys

import pytest
import torch

from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.srt.layers.quantization.kvfp4_tensor import FP4MXBlock16KVQuantizeUtil
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.parametrize(
    "batch,heads,kv_heads,dim,page_size,seq_lens",
    [
        (2, 8, 8, 64, 1, (5, 37)),
        (2, 8, 8, 128, 1, (5, 37)),
        (2, 32, 8, 128, 1, (5, 37)),
        (2, 4, 2, 80, 1, (5, 37)),
        (2, 16, 4, 128, 16, (5, 37)),
        (1, 8, 2, 256, 1, (41,)),
        (2, 32, 8, 128, 1, (5, 137)),
        (1, 32, 8, 128, 1, (730,)),
    ],
)
def test_fp4_decode_matches_plain_bf16(
    batch, heads, kv_heads, dim, page_size, seq_lens
):
    torch.manual_seed(1101)
    total = sum(seq_lens)
    slots = dim + total
    amplitude = torch.linspace(0.25, 1.75, slots, device="cuda").view(slots, 1, 1)
    k = torch.randn(slots, kv_heads, dim, device="cuda").bfloat16() * amplitude
    v = torch.randn(slots, kv_heads, dim, device="cuda").bfloat16() * amplitude
    q = torch.randn(batch, heads, dim, device="cuda").bfloat16()
    k_packed, k_scales = FP4MXBlock16KVQuantizeUtil.batched_quantize(k)
    v_packed, v_scales = FP4MXBlock16KVQuantizeUtil.batched_quantize(v)
    kv_indptr = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device="cuda",
    )
    permutation = torch.randperm(slots, device="cuda", dtype=torch.int32)
    kv_indices = permutation[:total]
    max_splits = 8 if seq_lens == (730,) else (64 if seq_lens[-1] == 137 else 4)
    num_splits = torch.full((batch,), max_splits, dtype=torch.int32, device="cuda")

    def run(k_input, v_input, k_sf=None, v_sf=None):
        o = torch.empty_like(q)
        mid = torch.full(
            (batch, heads, max_splits, dim),
            torch.nan,
            device="cuda",
            dtype=torch.float32,
        )
        lse = torch.full(
            (batch, heads, max_splits), torch.nan, device="cuda", dtype=torch.float32
        )
        natural_lse = torch.full(
            (batch, heads), torch.nan, device="cuda", dtype=torch.float32
        )
        decode_attention_fwd(
            q,
            k_input,
            v_input,
            o,
            kv_indptr,
            kv_indices,
            mid,
            lse,
            num_splits,
            max_splits,
            dim**-0.5,
            1.0,
            1.0,
            page_size=page_size,
            use_pdl=True,
            lse_out=natural_lse,
            k_fp4_scales=k_sf,
            v_fp4_scales=v_sf,
        )
        return o, mid, lse, natural_lse

    k_eager = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
        k_packed, k_scales, dtype=torch.bfloat16
    )
    v_eager = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
        v_packed, v_scales, dtype=torch.bfloat16
    )
    expected = run(k_eager, v_eager)
    actual = run(k_packed, v_packed, k_scales, v_scales)
    for name, expected_value, actual_value in zip(
        ["output", "mid_output", "split_lse", "natural_lse"], expected, actual
    ):
        print(
            name,
            "max_abs=",
            (actual_value.float() - expected_value.float()).abs().max().item(),
            "rms=",
            (actual_value.float() - expected_value.float())
            .square()
            .mean()
            .sqrt()
            .item(),
            "expected=",
            expected_value.flatten()[:3].tolist(),
            "actual=",
            actual_value.flatten()[:3].tolist(),
        )
        if name == "output" and seq_lens == (730,):
            # Long-context packed-tile reads have small FP32 mid/LSE differences.
            # Do not promise bitwise equivalence; bound BF16 output deviation.
            torch.testing.assert_close(actual_value, expected_value, rtol=0, atol=5e-3)
            rms = (actual_value.float() - expected_value.float()).square().mean().sqrt()
            assert rms.item() < 1e-4
        elif name == "output":
            torch.testing.assert_close(actual_value, expected_value, rtol=0, atol=0)
        else:
            torch.testing.assert_close(
                actual_value, expected_value, rtol=1e-5, atol=1e-5, equal_nan=True
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
