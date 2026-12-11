"""Source-only FP4 stage override tests. Metadata mocks, not CUDA/model execution."""

from __future__ import annotations

import types
import unittest
from importlib.machinery import ModuleSpec
from unittest import mock

from sglang.test.kernels.source_test_utils import (
    Device,
    MetaTensor,
    custom_test_case_base,
    function_from_file,
    register_cpu_ci,
)

register_cpu_ci(est_time=1, suite="base-a-test-cpu")
DECODE_ATTENTION = "python/sglang/kernels/ops/attention/decode_attention.py"


class StageRecorder:
    """Record the forwarded launch metadata, not model payload or numeric output."""

    def __init__(self, wrong_reported_depth=False):
        self.events = []
        self.wrong_reported_depth = wrong_reported_depth

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.events.append({"args": args, "kwargs": kwargs, "grid": grid})
            reported = (
                3 if self.wrong_reported_depth else kwargs["num_stages"]
            )
            return types.SimpleNamespace(
                metadata=types.SimpleNamespace(num_stages=reported)
            )

        return launch


def make_metadata():
    torch = types.SimpleNamespace(
        bfloat16="torch.bfloat16",
        uint8="torch.uint8",
        int64="torch.int64",
        int32="torch.int32",
    )
    gpu = Device()
    gpu.type = "cuda"
    result = {
        "torch": torch,
        "q": MetaTensor((8, 32, 128), torch.bfloat16, (6144, 128, 1), payload="q"),
        "k_buffer": MetaTensor(
            (131073, 8, 64), torch.uint8, (512, 64, 1), payload="packed-k"
        ),
        "v_buffer": MetaTensor(
            (131073, 8, 64), torch.uint8, (512, 64, 1), payload="packed-v"
        ),
        "k_scale_buffer": MetaTensor(
            (131073, 64), torch.uint8, (64, 1), payload="scale-k"
        ),
        "v_scale_buffer": MetaTensor(
            (131073, 64), torch.uint8, (64, 1), payload="scale-v"
        ),
        "kv_indptr": MetaTensor((9,), "torch.int32", (1,), payload="indptr"),
        "kv_indices": MetaTensor((131072,), "torch.int64", (1,), payload="indices"),
        "attn_logits": MetaTensor(
            (8, 32, 8, 128), "torch.float32", payload="logits"
        ),
        "attn_lse": MetaTensor((8, 32, 8), "torch.float32", payload="lse"),
        "num_splits": object(),
        "o": MetaTensor((8, 32, 128), torch.bfloat16, payload="output"),
    }
    # Metadata-only eligible GPU device: no allocation or device access occurs.
    for value in result.values():
        if isinstance(value, MetaTensor):
            value.device = gpu
    return result


class TestFP4GroupedStageOverride(custom_test_case_base()):
    def setUp(self):
        self.data = make_metadata()
        self.capture_mode = types.ModuleType(
            "sglang.srt.model_executor.runner_utils.capture_mode"
        )
        self.capture_mode.__spec__ = ModuleSpec(
            self.capture_mode.__name__, None, origin="capture_mode.py"
        )
        self.capture_mode.get_is_capture_mode = lambda: self.capturing
        self.capturing = False
        self.recorder = StageRecorder()
        self.module_globals = {
            "torch": self.data["torch"],
            "current_arch": lambda: types.SimpleNamespace(
                is_sm=lambda major, minor: (major, minor) == (12, 0)
            ),
            "_is_hip": False,
            "_is_gfx1250": False,
            "_MAX_SPLIT_PROGRAMS": 32,
            "_MIN_BLOCK_KV": 32,
            "triton": types.SimpleNamespace(
                cdiv=lambda a, b: (a + b - 1) // b,
                next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
            ),
            "_fp4_mx_is_aligned": self._get("_fp4_mx_is_aligned"),
            "_extract_kv_strides": self._get("_extract_kv_strides"),
            "_extract_fp4_mx_scale_strides": self._get(
                "_extract_fp4_mx_scale_strides"
            ),
            "_split_programs": lambda *args: 0,
            "_device_core_count": lambda _: 148,
            "_mla_launch_plan": lambda *args, **kwargs: (False, 0),
            "_v_tokens_last": lambda **kwargs: False,
            "_rotate_batch": lambda *args, **kwargs: False,
        }
        self.module_globals["_GROUPED_BLOCK_H"] = 16
        self.module_globals["_MIN_BLOCK_KV"] = 32
        self.module_globals["_MAX_SPLIT_PROGRAMS"] = 32
        self.module_globals["_fwd_grouped_kernel_stage1"] = self.recorder
        self.module_globals["triton"] = types.SimpleNamespace(
            cdiv=lambda a, b: (a + b - 1) // b,
            next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
        )
        # Ordinary grouped reduction path is separately captured to prove that
        # the new optional argument never reaches it or replaces its geometry.
        self.reduction_args = None
        self.reduction_kwargs = None

    def _get(self, name, globals_=None):
        if globals_ is None:
            globals_ = {
                "torch": self.data["torch"],
                "triton": self.module_globals["triton"]
                if hasattr(self, "module_globals")
                else None,
                "_GROUPED_BLOCK_H": 16,
            }
        return function_from_file(DECODE_ATTENTION, name, globals_)

    def prepare_decode_globals(self):
        helpers = self._get_helpers()
        helpers["decode_attention_fwd_normal"] = (
            lambda *args, **kwargs: self.fail("must not select native normal decode")
        )

        def reduce_stage(*args, **kwargs):
            self.reduction_args, self.reduction_kwargs = args, kwargs

        helpers["decode_attention_fwd_grouped"] = function_from_file(
            DECODE_ATTENTION, "decode_attention_fwd_grouped", helpers
        )
        helpers["decode_attention_fwd"] = function_from_file(
            DECODE_ATTENTION, "decode_attention_fwd", helpers
        )
        return helpers

    def _get_helpers(self):
        helpers = self.module_globals.copy()
        helpers["get_is_capture_mode"] = lambda: self.capturing

        def reduce_stage(*args, **kwargs):
            self.reduction_args = args
            self.reduction_kwargs = kwargs
        helper_specs = [
            "_fp4_mx_is_aligned",
            "_extract_kv_strides",
            "_extract_fp4_mx_scale_strides",
            "_grouped_head_tiles",
            "_fp4_mx_stage1_override_supported",
            "_grouped_stage1_override_kwargs",
        ]
        helpers["_decode_softmax_reducev_fwd"] = reduce_stage
        for name in helper_specs:
            helpers[name] = function_from_file(
                DECODE_ATTENTION, name, helpers
            )
        helpers["unpack_aux_tensors"] = lambda *args: (None, 0, 0, 0)
        helpers["_decode_grouped_att_m_fwd"] = function_from_file(
            DECODE_ATTENTION, "_decode_grouped_att_m_fwd", helpers
        )
        return helpers

    def call_public_decode(self, depth=None, *, capturing=False, wrong_reported_depth=False, sinks=None):
        data = self.data
        self.recorder.events.clear()
        self.recorder.wrong_reported_depth = wrong_reported_depth
        self.capturing = capturing
        self.reduction_args = None
        self.reduction_kwargs = None
        args = [
            data["q"], data["k_buffer"], data["v_buffer"], data["o"],
            data["kv_indptr"], data["kv_indices"], data["attn_logits"],
            data["attn_lse"], data["num_splits"], 8, 0.125, 1.0, 1.0,
        ]
        kwargs = {
            "logit_cap": 0.0,
            "has_mla": False,
            "use_pdl": True,
            "page_size": 1,
            "score_mod": None,
            "aux_tensors": None,
            "xai_temperature_len": -1,
            "sinks": sinks,
            "k_scale_buffer": data["k_scale_buffer"],
            "v_scale_buffer": data["v_scale_buffer"],
        }
        if depth is not None:
            kwargs["grouped_stage1_num_stages_override"] = depth
        helpers = self.prepare_decode_globals()
        helpers["_fwd_grouped_kernel_stage1"] = self.recorder
        with mock.patch.dict("sys.modules", {self.capture_mode.__name__: self.capture_mode}):
            helpers["decode_attention_fwd"](*args, **kwargs)
        self.assertEqual(len(self.recorder.events), 1)
        return self.recorder.events[-1]

    def test_default_has_no_override_and_compiled_matches_n64_stages3(self):
        result = self.call_public_decode()
        last = result["kwargs"]
        self.assertEqual(last["num_stages"], 3)
        self.assertNotIn("grouped_stage1_num_stages_override", last)
        self.assertFalse(self.capturing)

    def test_n64_stages1_is_only_modified_pipeline_setting(self):
        baseline = self.call_public_decode()
        result = self.call_public_decode(depth=1, capturing=True)
        launch = result["kwargs"]
        self.assertEqual(launch["num_stages"], 1)
        self.assertEqual(launch["num_warps"], 4)
        self.assertEqual(launch["BLOCK_N"], 64)
        self.assertEqual(launch["BLOCK_H"], 16)
        self.assertEqual(launch["BLOCK_DMODEL"], 128)
        self.assertEqual(launch["BLOCK_DV"], 128)
        self.assertEqual(launch["MIN_BLOCK_KV"], 32)
        self.assertEqual(launch["PAGE_SIZE"], 1)
        self.assertTrue(launch["IS_FP4_MX_BLOCK16"])
        self.assertTrue(launch["IS_FP4_ALIGNED"])
        self.assertEqual(launch["USE_PDL"], True)
        indices = result["args"]
        self.assertEqual(
            indices[9:19],
            (6144, 128, 512, 64, 512, 64, 512, 512, 512, 512),
        )
        for key in ("stride_sk_bs", "stride_sk_h", "stride_sk_page", "stride_sk_tok"):
            self.assertEqual(launch[key], {"stride_sk_bs": 64, "stride_sk_h": 8, "stride_sk_page": 64, "stride_sk_tok": 64}[key])
        indices = result["args"]
        self.assertIs(indices[0], self.data["q"])
        self.assertIs(indices[1], self.data["k_buffer"])
        self.assertIs(indices[2], self.data["v_buffer"])
        self.assertIs(indices[4], self.data["kv_indptr"])
        self.assertIs(indices[5], self.data["kv_indices"])
        self.assertIs(indices[8], self.data["num_splits"])
        self.assertIs(indices[6], self.data["attn_logits"])
        self.assertIs(indices[7], self.data["attn_lse"])
        self.assertIs(launch["K_Scale_Buffer"], self.data["k_scale_buffer"])
        self.assertIs(launch["V_Scale_Buffer"], self.data["v_scale_buffer"])
        self.assertEqual(set(baseline["kwargs"]), set(launch))
        self.assertIsNotNone(self.reduction_kwargs)
        self.assertTrue(self.reduction_kwargs["is_fp4_mx_block16"])
        self.assertNotIn(
            "grouped_stage1_num_stages_override", self.reduction_kwargs
        )

    def test_override_shape_gate(self):
        gate = function_from_file(DECODE_ATTENTION, "_fp4_mx_stage1_override_supported", self._get_helpers())
        data = self.data
        kwargs = {
            "q": data["q"],
            "k_buffer": data["k_buffer"],
            "v_buffer": data["v_buffer"],
            "k_scale_buffer": data["k_scale_buffer"],
            "v_scale_buffer": data["v_scale_buffer"],
            "kv_indices": data["kv_indices"],
            "kv_indptr": data["kv_indptr"],
            "is_fp4_mx_block16": True,
            "use_pdl": True,
            "page_size": 1,
            "has_mla": False,
            "aligned": True,
            "score_mod": None,
            "xai_temperature_len": -1,
        }
        self.assertTrue(gate(**kwargs))
        negative = {
            "use_pdl": False,
            "page_size": 2,
            "has_mla": True,
            "aligned": False,
            "score_mod": lambda x: x,
            "xai_temperature_len": 32,
            "is_fp4_mx_block16": False,
        }
        for field, value in negative.items():
            with self.subTest(field=field):
                self.assertFalse(gate(**kwargs | {field: value}))
        unsupported = data["q"].reshape(4, 32, 128)
        with self.subTest(shape="wrong_batch"):
            self.assertFalse(gate(**kwargs | {"q": unsupported}))
        for field in (
            "q", "k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer",
            "kv_indices", "kv_indptr",
        ):
            with self.subTest(missing=field):
                self.assertFalse(gate(**kwargs | {field: None}))
        for field, stride in (("k_buffer", (512, 64, 2)), ("v_scale_buffer", (64, 2))):
            with self.subTest(wrong_stride=field):
                new_tensor = MetaTensor(
                    kwargs[field].shape,
                    kwargs[field].dtype,
                    stride,
                    device=kwargs[field].device,
                )
                self.assertFalse(gate(**kwargs | {field: new_tensor}))

        def clone_field(field, **updates):
            source = kwargs[field]
            values = {
                "shape": source.shape,
                "dtype": source.dtype,
                "stride": source.stride(),
                "device": source.device,
            }
            values.update(updates)
            return MetaTensor(**values)

        for field, updates in (
            ("kv_indices", {"dtype": "torch.int32"}),
            ("kv_indptr", {"dtype": "torch.int64"}),
            ("kv_indices", {"shape": (131072, 1), "stride": (1, 1)}),
            ("kv_indptr", {"shape": (9, 1), "stride": (1, 1)}),
            ("kv_indptr", {"shape": (10,), "stride": (1,)}),
            ("kv_indices", {"stride": (2,)}),
            ("kv_indptr", {"stride": (2,)}),
        ):
            with self.subTest(csr_field=field, updates=updates):
                self.assertFalse(gate(**kwargs | {field: clone_field(field, **updates)}))

        with self.subTest(device="cpu"):
            self.assertFalse(gate(**kwargs | {"q": clone_field("q", device=Device())}))
        other_gpu = Device()
        other_gpu.type = "cuda"
        other_gpu.index = 1
        with self.subTest(device="different_cuda_device"):
            self.assertFalse(
                gate(**kwargs | {"k_buffer": clone_field("k_buffer", device=other_gpu)})
            )

    def test_unsupported_direct_call_retains_original_or_rejects_capture(self):
        q_dtype = self.data["q"].dtype
        self.data["q"].dtype = "torch.float16"
        original = self.call_public_decode(depth=1, capturing=False)
        self.assertEqual(original["kwargs"]["num_stages"], 3)
        with self.assertRaises(RuntimeError):
            self.call_public_decode(depth=1, capturing=True)
        self.data["q"].dtype = q_dtype

        for field, wrong_dtype in (
            ("kv_indices", "torch.int32"),
            ("kv_indptr", "torch.int64"),
        ):
            with self.subTest(csr_dtype=field):
                dtype = self.data[field].dtype
                try:
                    self.data[field].dtype = wrong_dtype
                    result = self.call_public_decode(depth=1, capturing=False)
                    self.assertEqual(result["kwargs"]["num_stages"], 3)
                    with self.assertRaises(RuntimeError):
                        self.call_public_decode(depth=1, capturing=True)
                    self.assertEqual(self.recorder.events, [])
                finally:
                    self.data[field].dtype = dtype

    def test_sink_calls_preserve_default_but_capture_is_rejected(self):
        sinks = MetaTensor((8, 32), self.data["torch"].bfloat16)
        result = self.call_public_decode(depth=1, capturing=False, sinks=sinks)
        self.assertEqual(result["kwargs"]["num_stages"], 3)
        with self.assertRaises(RuntimeError):
            self.call_public_decode(depth=1, capturing=True, sinks=sinks)
        self.assertEqual(self.recorder.events, [])

    def test_bad_integer_depth_is_rejected_before_launch(self):
        with self.assertRaises(ValueError):
            self.call_public_decode(depth=2)
        self.assertEqual(len(self.recorder.events), 0)

    def test_compiled_depth_mismatch_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self.call_public_decode(depth=1, capturing=True, wrong_reported_depth=True)


if __name__ == "__main__":
    unittest.main()
