import unittest

import torch

from sglang.kernels.ops.attention.extend_attention import (
    build_unified_kv_indices,
    extend_attention_fwd,
    extend_attention_fwd_unified,
)
from sglang.srt.layers.quantization.kvfp4_tensor import FP4MXBlock16KVQuantizeUtil
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=31, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] == 12,
    "requires SM120 shared-memory budget",
)
class TestFP4MXExtendSM120(CustomTestCase):
    """SM120 FP16-query/FP4-MX-prefix extend resource and output regression.

    FP4-MX prefix decodes to BF16. Mixed FP4-prefix/FP16-query dots use FP32
    operands, which made N128 exceed SM120 shared memory before numerical checks.
    Removing the N64 guard therefore turns these real CUDA calls into launch
    failures, rather than merely changing their output values.

    This validates kernel launch and attention outputs, not model/text accuracy.
    """

    def _make_fixture(self):
        device = get_device()
        dtype = torch.float16
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        h_q, h_kv, head_dim = 32, 8, 128
        prefix_lens, extend_lens = [19, 80], [7, 35]
        total_prefix, total_extend = sum(prefix_lens), sum(extend_lens)
        pool_tokens = total_prefix + total_extend + 64

        k_fp4, k_sf = FP4MXBlock16KVQuantizeUtil.batched_quantize(
            torch.randn(pool_tokens, h_kv, head_dim, dtype=dtype, device=device)
        )
        v_fp4, v_sf = FP4MXBlock16KVQuantizeUtil.batched_quantize(
            torch.randn(pool_tokens, h_kv, head_dim, dtype=dtype, device=device)
        )
        for raw, scales in ((k_fp4, k_sf), (v_fp4, v_sf)):
            self.assertEqual(raw.shape, (205, 8, 64))
            self.assertEqual(raw.dtype, torch.uint8)
            self.assertEqual(scales.shape, (205, 64))
            self.assertEqual(scales.dtype, torch.uint8)

        # The oracle comes from the original raw-cache conversion, never from
        # the pre-quantization random inputs or a second dequantization formula.
        k_ref = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
            k_fp4, k_sf, dtype=torch.float16
        )
        v_ref = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
            v_fp4, v_sf, dtype=torch.float16
        )
        self.assertEqual(k_ref.dtype, torch.float16)
        self.assertEqual(v_ref.dtype, torch.float16)

        perm = torch.randperm(pool_tokens, device=device, dtype=torch.int32)
        prefix_kv_indices = perm[:total_prefix]
        extend_kv_indices = perm[total_prefix : total_prefix + total_extend]
        self.assertEqual(prefix_kv_indices.numel(), 99)
        self.assertEqual(extend_kv_indices.numel(), 42)
        self.assertTrue(
            torch.equal(torch.cat((prefix_kv_indices, extend_kv_indices)), perm[:141])
        )
        prefix_indptr = torch.tensor(
            [0, prefix_lens[0], total_prefix], dtype=torch.int32, device=device
        )
        qo_indptr = torch.tensor(
            [0, extend_lens[0], total_extend], dtype=torch.int32, device=device
        )
        self.assertEqual(prefix_indptr.cpu().tolist(), [0, 19, 99])
        self.assertEqual(qo_indptr.cpu().tolist(), [0, 7, 42])

        q = torch.randn(total_extend, h_q, head_dim, dtype=dtype, device=device)
        self.assertEqual(q.shape, (42, 32, 128))
        self.assertEqual(q.dtype, torch.float16)
        return {
            "q": q,
            "k_ext": k_ref[extend_kv_indices].contiguous(),
            "v_ext": v_ref[extend_kv_indices].contiguous(),
            "k_fp4": k_fp4,
            "v_fp4": v_fp4,
            "k_ref": k_ref,
            "v_ref": v_ref,
            "k_sf": k_sf,
            "v_sf": v_sf,
            "prefix_lens": prefix_lens,
            "extend_lens": extend_lens,
            "total_prefix": total_prefix,
            "extend_kv_indices": extend_kv_indices,
            "prefix_kv_indices": prefix_kv_indices,
            "prefix_indptr": prefix_indptr,
            "qo_indptr": qo_indptr,
            "sm_scale": 1.0 / (head_dim**0.5),
        }

    def test_fp16_query_fp4_prefix_two_stage(self):
        f = self._make_fixture()
        output = torch.empty_like(f["q"])
        expected = torch.empty_like(f["q"])
        common = (
            f["q"],
            f["k_ext"],
            f["v_ext"],
            f["qo_indptr"],
            f["prefix_indptr"],
            f["prefix_kv_indices"],
        )
        extend_attention_fwd(
            *common[:3],
            output,
            f["k_fp4"],
            f["v_fp4"],
            *common[3:],
            None,
            True,
            None,
            max(f["extend_lens"]),
            1.0,
            1.0,
            sm_scale=f["sm_scale"],
            page_size=1,
            k_scale_buffer=f["k_sf"],
            v_scale_buffer=f["v_sf"],
        )
        extend_attention_fwd(
            *common[:3],
            expected,
            f["k_ref"],
            f["v_ref"],
            *common[3:],
            None,
            True,
            None,
            max(f["extend_lens"]),
            1.0,
            1.0,
            sm_scale=f["sm_scale"],
            page_size=1,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, atol=1e-3, rtol=1e-3)

    def test_fp16_query_fp4_prefix_unified(self):
        f = self._make_fixture()
        unified_indptr, unified_indices, prefix_lens = build_unified_kv_indices(
            f["prefix_indptr"],
            f["prefix_kv_indices"],
            f["qo_indptr"][:-1],
            torch.tensor(f["extend_lens"], dtype=torch.int32, device=f["q"].device),
            f["extend_kv_indices"],
            len(f["prefix_lens"]),
        )
        output = torch.empty_like(f["q"])
        expected = torch.empty_like(f["q"])
        extend_attention_fwd_unified(
            f["q"],
            output,
            f["k_fp4"],
            f["v_fp4"],
            1.0,
            1.0,
            f["qo_indptr"],
            unified_indptr,
            unified_indices,
            prefix_lens.to(torch.int32),
            max(f["extend_lens"]),
            sm_scale=f["sm_scale"],
            is_causal=True,
            page_size=1,
            k_scale_buffer=f["k_sf"],
            v_scale_buffer=f["v_sf"],
        )
        extend_attention_fwd_unified(
            f["q"],
            expected,
            f["k_ref"],
            f["v_ref"],
            1.0,
            1.0,
            f["qo_indptr"],
            unified_indptr,
            unified_indices,
            prefix_lens.to(torch.int32),
            max(f["extend_lens"]),
            sm_scale=f["sm_scale"],
            is_causal=True,
            page_size=1,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
