import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend  # isort: skip

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _raw_cache():
    """A canonical packed layout for CPU-only routing and metadata tests."""
    return (
        torch.zeros((3, 2, 64), dtype=torch.uint8),
        torch.ones((3, 2, 64), dtype=torch.uint8),
        torch.zeros((3, 16), dtype=torch.uint8),
        torch.ones((3, 16), dtype=torch.uint8),
    )


def _plain_cache():
    return (
        torch.zeros((3, 2, 128), dtype=torch.bfloat16),
        torch.ones((3, 2, 128), dtype=torch.bfloat16),
    )


def _layer_proxy(raw, plain):
    return SimpleNamespace(
        view_layer_id=0,
        view=SimpleNamespace(
            quant_method=SimpleNamespace(name="fp4_mx_block16"),
            get_raw_kv_buffer=lambda layer_id: raw,
        ),
        kv=lambda: plain,
    )


class TestFP4MXBlock16TritonBackend(CustomTestCase):
    def test_fp4_decode_uses_raw_layer_view_and_stateless_scales(self):
        backend = TritonAttnBackend.__new__(TritonAttnBackend)
        backend.fp4_mx_block16_decode = True
        first = _raw_cache()
        second = _raw_cache()
        plain = _plain_cache()
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda layer_id: _layer_proxy(
                    first if layer_id == 0 else second, plain
                )
            )
        )

        for layer_id, expected in ((0, first), (1, second)):
            layer = SimpleNamespace(layer_id=layer_id, qk_head_dim=128, v_head_dim=128)
            actual = backend._decode_kv_tensors(layer)
            self.assertEqual(len(actual), len(expected))
            self.assertTrue(
                all(value is reference for value, reference in zip(actual, expected))
            )

    def test_plain_decode_keeps_existing_reader(self):
        backend = TritonAttnBackend.__new__(TritonAttnBackend)
        backend.fp4_mx_block16_decode = False
        k, v = object(), object()
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(read=lambda layer_id: BareLayer((k, v)))
        )

        class BareLayer:
            def __init__(self, buffers):
                self.buffers = buffers

            def kv(self):
                return self.buffers

        result = backend._decode_kv_tensors(SimpleNamespace(layer_id=0))
        self.assertIs(result[0], k)
        self.assertIs(result[1], v)
        self.assertEqual(result[2:], (None, None))

    def test_fp4_decode_fast_path_scope(self):
        cases = [
            ("fp4_mx_block16", False, (), True),
            ("fp4_mx_block16", True, (), False),
            ("fp4_mx_block16", False, ("swa",), False),
            ("nvfp4", False, (), False),
        ]
        with patch("sglang.srt.layers.attention.triton_backend._is_cuda", True):
            for name, use_mla, window_sub_pools, expected in cases:
                with self.subTest(name=name, use_mla=use_mla, windows=window_sub_pools):
                    backend = TritonAttnBackend.__new__(TritonAttnBackend)
                    backend.use_mla = use_mla
                    backend.runner_ids = SimpleNamespace(
                        window_sub_pools=window_sub_pools
                    )
                    backend.token_to_kv_pool = SimpleNamespace(
                        quant_method=SimpleNamespace(name=name)
                    )
                    self.assertIs(backend._uses_fp4_mx_block16_decode(), expected)

    def test_fp4_decode_requires_cuda(self):
        backend = TritonAttnBackend.__new__(TritonAttnBackend)
        backend.use_mla = False
        backend.runner_ids = SimpleNamespace(window_sub_pools=[])
        backend.token_to_kv_pool = SimpleNamespace(
            quant_method=SimpleNamespace(name="fp4_mx_block16")
        )
        with patch("sglang.srt.layers.attention.triton_backend._is_cuda", False):
            self.assertFalse(backend._uses_fp4_mx_block16_decode())

    def test_unsupported_dimensions_and_layouts_fall_back(self):
        backend = TritonAttnBackend.__new__(TritonAttnBackend)
        backend.fp4_mx_block16_decode = True
        plain = _plain_cache()
        raw = _raw_cache()
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(read=lambda layer_id: _layer_proxy(raw, plain))
        )

        layer = SimpleNamespace(layer_id=0, qk_head_dim=40, v_head_dim=128)
        result = backend._decode_kv_tensors(layer)
        self.assertIs(result[0], plain[0])
        self.assertIs(result[1], plain[1])
        self.assertEqual(result[2:], (None, None))

        k, v, k_scales, v_scales = raw
        padded_scales = torch.zeros((3, 32), dtype=torch.uint8)[:, :16]
        third_dimensional_scales = torch.zeros((3, 2, 8), dtype=torch.uint8)
        for label, k_bad_sf, v_bad_sf in (
            ("padded", padded_scales, padded_scales),
            ("3d", third_dimensional_scales, third_dimensional_scales),
        ):
            with self.subTest(layout=label):
                bad_raw = (k, v, k_bad_sf, v_bad_sf)
                backend.token_to_kv_pool.layer_router.read = lambda layer_id: (
                    _layer_proxy(bad_raw, plain)
                )
                result = backend._decode_kv_tensors(
                    SimpleNamespace(layer_id=0, qk_head_dim=128, v_head_dim=128)
                )
                self.assertIs(result[0], plain[0])
                self.assertIs(result[1], plain[1])
                self.assertEqual(result[2:], (None, None))

    def test_value_width_does_not_materialize_fp4_pool(self):
        with patch(
            "sglang.srt.layers.attention.triton_backend.mambaish_config",
            lambda config: None,
        ):
            backend = TritonAttnBackend.__new__(TritonAttnBackend)
            backend.fp4_mx_block16_decode = True
            backend.use_mla = False
            backend.sliding_window_size = None
            backend.runner_ids = SimpleNamespace(window_sub_pools=[])

            pool = SimpleNamespace(
                get_v_head_dim=lambda: 128,
                get_value_buffer=lambda *args: (_ for _ in ()).throw(
                    AssertionError("width must not require full-pool dequantization")
                ),
            )
            model = SimpleNamespace(
                token_to_kv_pool=pool,
                model_config=SimpleNamespace(
                    v_head_dim=128,
                    swa_v_head_dim=None,
                    swa_head_dim=None,
                ),
            )
            self.assertEqual(backend._value_widths(model), (128, ()))


if __name__ == "__main__":
    unittest.main()
