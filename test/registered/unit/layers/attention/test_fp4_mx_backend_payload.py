"""Source-only backend payload forwarding checks; no inference or CUDA imports."""

from __future__ import annotations

import types
import unittest
from importlib.machinery import ModuleSpec
from unittest import mock

from sglang.test.kernels.source_test_utils import (
    MetaTensor,
    custom_test_case_base,
    function_from_file,
    register_cpu_ci,
)

register_cpu_ci(est_time=1, suite="base-a-test-cpu")
BACKEND_SOURCE = "python/sglang/srt/layers/attention/triton_backend.py"


class PayloadHarness:
    @staticmethod
    def make_layer():
        return types.SimpleNamespace(
            qk_head_dim=128,
            v_head_dim=128,
            tp_q_head_num=32,
            tp_kv_head_num=8,
            layer_id=0,
            sliding_window_size=None,
            logit_capping_method=None,
            logit_cap=0.0,
            scaling=0.125,
            k_scale=None,
            v_scale=None,
            k_scale_float=1.0,
            v_scale_float=1.0,
            xai_temperature_len=-1,
            out_dtype=None,
        )

    def make(self, mode="capture", label="fp4_mx_n64_stage1"):
        data = {
            "q": MetaTensor((8, 32, 128), "torch.bfloat16", (6144, 128, 1), payload="q"),
            "k_raw": MetaTensor((131073, 8, 64), "torch.uint8", (512, 64, 1), payload="k"),
            "v_raw": MetaTensor((131073, 8, 64), "torch.uint8", (512, 64, 1), payload="v"),
            "k_scale": MetaTensor((131073, 64), "torch.uint8", (64, 1), payload="sk"),
            "v_scale": MetaTensor((131073, 64), "torch.uint8", (64, 1), payload="sv"),
            "kv_indices": MetaTensor((65536,), "torch.int64", (1,), payload="indices"),
            "kv_indptr": MetaTensor((9,), "torch.int32", (1,), payload="indptr"),
        }
        data["splits"] = object()
        metadata = types.SimpleNamespace(
            kv_indptr=data["kv_indptr"],
            kv_indices=data["kv_indices"],
            num_kv_splits=data["splits"],
            attn_logits=MetaTensor((8, 32, 8, 128), "torch.float32"),
            attn_lse=MetaTensor((8, 32, 8), "torch.float32"),
            extra_attn_logits={},
            lean_Mp=None,
            lean_Lp=None,
            lean_Op=None,
            lean_locks=None,
            uneven_batch=None,
        )
        caller = types.SimpleNamespace(
            mode=mode,
            capture_label=label,
            data=data,
            metadata=metadata,
            captured={},
            layer=self.make_layer(),
        )
        return caller

    def build(self, caller):
        torch = types.SimpleNamespace(
            bfloat16="torch.bfloat16",
            empty_like=lambda tensor, dtype=None: MetaTensor(
                tensor.shape, dtype, payload="new-out"
            ),
        )
        caller.captured["kwargs"] = None
        caller.captured["args"] = None

        def save(*args, **kwargs):
            caller.captured["args"] = args
            caller.captured["kwargs"] = kwargs
            return kwargs.get("grouped_stage1_num_stages_override")

        caller.backend = types.SimpleNamespace(
            use_mla=False,
            dcp_size=1,
            is_draft_runner=False,
            sliding_window_size=None,
            enable_deterministic=False,
            page_size=1,
            use_pdl=True,
            use_lablem=False,
            max_kv_splits=8,
            decode_split_min_tokens=0,
            enable_lean_attention=False,
            split_kv=False,
            requires_same_device=True,
            forward_metadata=caller.metadata,
        )
        caller.backend._read_kv_buffers = lambda layer: (
            caller.data["k_raw"], caller.data["v_raw"], caller.data["k_scale"], caller.data["v_scale"]
        )
        caller.backend._set_kv_buffer = lambda *args, **kwargs: self.fail(
            "test configuration must not mutate cache"
        )
        caller.backend.decode_attention_fwd = save
        caller.backend._lean_decode_seqlen_gate = lambda *args, **kwargs: False
        caller.backend._lean_capture_policy = lambda *args, **kwargs: False
        self.globals = {
            "torch": torch,
            "decode_attention_type_factory": object,
            "rel_bias_score_mod": lambda bias, score, aux: (None, None),
            "get_is_capture_mode": lambda: caller.mode == "capture",
            "logit_capping_mod": lambda _, cap: cap,
            "_is_hip": False,
            "envs": types.SimpleNamespace(
                SGLANG_DISABLE_LEAN_ATTENTION=types.SimpleNamespace(get=lambda: False),
            ),
        }
        return caller.backend


class TestBackendPayload(custom_test_case_base()):
    def _exercise_payload(self, mode, expected_depth):
        harness = PayloadHarness()
        caller = harness.make(mode=mode)
        # Test exactly the real Triton forward_decode call. It performs reshape,
        # metadata extraction and the capture-label kwargs, no GPU operation.
        backend = harness.build(caller)
        harness.globals.update(
            get_capture_attention_variant=lambda: caller.capture_label,
            FP4MX_LONG_PIPELINE_GRAPH_LABEL="fp4_mx_n64_stage1",
        )
        harness.globals["_fp4_mx_capture_stage1_kwargs"] = function_from_file(
            BACKEND_SOURCE, "_fp4_mx_capture_stage1_kwargs", harness.globals
        )
        fwd = function_from_file(
            BACKEND_SOURCE,
            "forward_decode",
            harness.globals,
        )
        backend.forward_decode = fwd.__get__(backend, type(backend))
        env_mod = types.ModuleType("sglang.srt.environ")
        env_mod.envs = harness.globals["envs"]
        capture_name = "sglang.srt.model_executor.runner_utils.capture_mode"
        capture_mod = types.ModuleType(capture_name)
        capture_mod.get_is_capture_mode = lambda: caller.mode == "capture"
        capture_mod.get_capture_attention_variant = lambda: caller.capture_label
        stub_modules = {env_mod.__name__: env_mod, capture_name: capture_mod}
        for name in (
            "sglang", "sglang.srt", "sglang.srt.model_executor",
            "sglang.srt.model_executor.runner_utils",
        ):
            module = types.ModuleType(name)
            module.__path__ = []
            module.__spec__ = ModuleSpec(name, None, is_package=True)
            stub_modules[name] = module
        for module in (env_mod, capture_mod):
            module.__spec__ = ModuleSpec(module.__name__, None)
        with mock.patch.dict("sys.modules", stub_modules):
            backend.forward_decode(
                caller.data["q"],
                MetaTensor((8, 128), "torch.bfloat16"),
                MetaTensor((8, 128), "torch.bfloat16"),
                caller.layer,
                caller,
                save_kv_cache=False,
            )
        incoming = caller.captured
        kwargs = incoming["kwargs"]
        self.assertIsNotNone(kwargs)
        if expected_depth is None:
            self.assertNotIn("grouped_stage1_num_stages_override", kwargs)
        else:
            self.assertEqual(kwargs.get("grouped_stage1_num_stages_override"), expected_depth)
        args = incoming["args"]
        self.assertIs(args[8], caller.data["splits"])
        self.assertIs(args[4], caller.data["kv_indptr"])
        self.assertIs(args[5], caller.data["kv_indices"])
        self.assertEqual(args[0]._payload, "q")
        self.assertEqual(args[1]._payload, "k")
        self.assertEqual(args[2]._payload, "v")
        self.assertIs(
            kwargs["k_scale_buffer"], caller.data["k_scale"]
        )
        self.assertIs(kwargs["v_scale_buffer"], caller.data["v_scale"])
        self.assertTrue(kwargs["use_pdl"])

    def test_fast_capture_preserves_raw_forwarding_and_adds_stage1(self):
        self._exercise_payload("capture", 1)

    def test_replay_does_not_forward_capture_stage_override(self):
        self._exercise_payload("replay", None)


if __name__ == "__main__":
    unittest.main()
