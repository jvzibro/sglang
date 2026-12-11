"""Source-only selector/parser/admission tests. No torch, GPU or msgspec required."""

from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import importlib
import subprocess
import sys
import types
import unittest
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Optional
from unittest import mock

from sglang.test.kernels.source_test_utils import (
    CpuLengths,
    DecodeMode,
    FakeGraphBackend,
    class_from_file,
    custom_test_case_base,
    function_from_file,
    import_source,
    install_dependency_stubs,
    register_cpu_ci,
    source_file,
    source_root,
)

GRAPH_VARIANTS = "python/sglang/srt/layers/attention/graph_variants.py"
BACKEND = "python/sglang/srt/layers/attention/triton_backend.py"
RUNTIME_CONTEXT = "python/sglang/srt/runtime_context.py"
RUNNER = "python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py"
SHAPE_KEY = "python/sglang/srt/model_executor/runner/shape_key.py"
EXEC_FIELDS = "python/sglang/srt/arg_groups/fields/exec_.py"
SERVER_ARGS = "python/sglang/srt/server_args.py"
FOUNDRY = "python/sglang/srt/utils/foundry_adapter.py"
BASE_RUNNER = "python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py"
FLAG = "triton_attention_fp4_mx_long_decode_seq_len_range"
BASE_COMMIT = "f0614b171d22b72ebb81097f268729b22714e2f3"
BASE_ORDER_SHA256 = "ebf7587386c8daf3944b3904f5e895c7c0a661fb0d948de276dc7bd216fd9cab"


def install_synthetic_imports():
    install_dependency_stubs()
    variants = import_source(GRAPH_VARIANTS, "sglang.srt.layers.attention.graph_variants")
    return variants


def forward_batch(lengths=None, batch=8, mode=None, batch_size=None, spec_info=None):
    return types.SimpleNamespace(
        batch_size=batch if batch_size is None else batch_size,
        seq_lens_cpu=CpuLengths([1024] * batch if lengths is None else lengths),
        forward_mode=DecodeMode() if mode is None else mode,
        spec_info=spec_info,
    )


class FakeLogger:
    def __init__(self):
        self.warnings = []

    def warning(self, message, *args):
        self.warnings.append(str(message) % args if args else message)


class FactoryHarness:
    @staticmethod
    def backend(tp_size=1):
        if not hasattr(FactoryHarness, "torch"):
            FactoryHarness.torch = types.SimpleNamespace(
                bfloat16="bf16-marker",
                cuda=types.SimpleNamespace(),
            )
        torch = FactoryHarness.torch
        torch.cuda.get_device_capability = lambda gpu_id: (12, 0)
        kv = types.SimpleNamespace(
            view=types.SimpleNamespace(
                quant_method=types.SimpleNamespace(name="fp4_mx_block16"),
                get_raw_kv_buffer=lambda: None,
            )
        )
        router = types.SimpleNamespace(read=lambda index: kv)
        assert FactoryHarness.layer_validator(kv) is True
        mr = types.SimpleNamespace(
            gpu_id=0,
            is_draft_worker=False,
            spec_algorithm=types.SimpleNamespace(is_speculative=lambda: False),
            lora_manager=None,
            model_config=types.SimpleNamespace(
                dtype="bf16-marker", quantization=None, head_dim=128
            ),
            server_args=None,
        )
        backend = types.SimpleNamespace(
            use_mla=False,
            dcp_size=1,
            sliding_window_size=None,
            page_size=1,
            enable_deterministic=False,
            use_pdl=True,
            num_head=32,
            num_kv_head=8,
            v_head_dim=128,
            model_runner=mr,
            token_to_kv_pool=types.SimpleNamespace(start_layer=0),
            kv_layers=router,
            _is_fp4_mx_block16_layer=FactoryHarness.layer_validator,
        )
        # Deliberate single-accessor fixture for the TP branch. The getter body
        # is the real runtime_context accessor; no real topology is published.
        getter = function_from_file(
            RUNTIME_CONTEXT, "get_parallel",
            {"_PARALLEL": types.SimpleNamespace(tp_size=tp_size)},
        )
        backend.parallel_reader = mock.Mock(wraps=getter)
        scope = function_from_file(
            BACKEND, "_fp4_mx_scope_is_supported",
            {"torch": torch, "get_parallel": backend.parallel_reader},
        )
        backend._fp4_mx_scope_is_supported = scope.__get__(backend, type(backend))
        return backend

    @staticmethod
    def layer_validator(kv_layer):
        fn = function_from_file(
            BACKEND, "_is_fp4_mx_block16_layer", globals() | {"_is_hip": False}
        )
        return fn(kv_layer)

    @staticmethod
    def factory(interval, *, supported=True, foundry=False, tp_size=1):
        if supported:
            scope = FactoryHarness.backend(tp_size)
        else:
            scope = types.SimpleNamespace(_fp4_mx_scope_is_supported=lambda: supported)
        calls = []

        def get_foundry_adapter():
            calls.append("get_foundry_adapter")
            return types.SimpleNamespace(enabled=foundry, mode=None)

        module = types.ModuleType("sglang.srt.utils.foundry_adapter")
        module.__spec__ = ModuleSpec(module.__name__, None)
        module.get_foundry_adapter = get_foundry_adapter
        return FactoryHarness.make_factory(interval, tp_size), scope, calls, module

    @staticmethod
    def make_factory(interval, tp_size=1):
        FactoryHarness.backend(tp_size)
        variants = variants_storage
        return function_from_file(
            BACKEND,
            "get_decode_graph_variants",
            globals()
            | {
                "get_exec": lambda: types.SimpleNamespace(
                    kernel=types.SimpleNamespace(**{FLAG: interval})
                ),
                "get_parallel": function_from_file(
                    RUNTIME_CONTEXT, "get_parallel",
                    {"_PARALLEL": types.SimpleNamespace(tp_size=tp_size)},
                ),
                "ForwardMode": types.SimpleNamespace(DECODE="decode"),
                "Fp4MxLongGraphVariants": variants.Fp4MxLongGraphVariants,
                "validate_fp4_mx_decode_seq_len_range": variants.validate_fp4_mx_decode_seq_len_range,
                "logger": fake_logger,
                "torch": FactoryHarness.torch,
            },
        )


variants_storage = install_synthetic_imports()
fake_logger = FakeLogger()


register_cpu_ci(est_time=1, suite="base-a-test-cpu")
CustomTestCase = custom_test_case_base()


def foundry_import_namespace(adapter):
    modules = {}
    for name in ("sglang", "sglang.srt", "sglang.srt.utils"):
        package = types.ModuleType(name)
        package.__path__ = []
        package.__spec__ = ModuleSpec(name, None, is_package=True)
        modules[name] = package
    modules[adapter.__name__] = adapter
    return modules


def _field_order(source):
    tree = ast.parse(source)
    assignment = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id == "POSITIONAL_FIELD_ORDER"
            for target in node.targets
        )
    )
    return list(ast.literal_eval(assignment.value))


class ShapeKeyBackend:
    """Exact key membership used by FullCudaGraphBackend, without CUDA graphs."""

    def __init__(self, shape_key_cls, available):
        self.shape_key_cls = shape_key_cls
        self._graphs = {
            self.shape_key_cls(size=size, attention_variant=variant): object()
            for size, variant in available
        }
        self.queries = []

    def can_run(self, forward_batch, key):
        self.queries.append(key)
        return key in self._graphs


def make_decode_control(
    raw_bs, available, *, native=False, variant=True, disable_padding=False
):
    """Build a metadata-only runner; native=True requires the real imported class."""
    if native:
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )
        from sglang.srt.model_executor.runner.shape_key import ShapeKey
        from sglang.srt.layers.attention.graph_variants import Fp4MxLongGraphVariants

        variant_cls = Fp4MxLongGraphVariants

        runner_cls = DecodeCudaGraphRunner
        runner = runner_cls.__new__(runner_cls)
        key_cls = ShapeKey
    else:
        runner = types.SimpleNamespace()
        variant_cls = variants_storage.Fp4MxLongGraphVariants
        key_cls = class_from_file(
            SHAPE_KEY,
            "ShapeKey",
            {"dataclasses": dataclasses, "dataclass": dataclasses.dataclass},
        )
    backend = ShapeKeyBackend(key_cls, available)
    runner.disable_padding = disable_padding
    runner.ragged_verify_mode = False
    runner.captured_req_width = 1
    runner.capture_bs = (4, 8)
    runner.max_bs = 8
    runner.require_mlp_tp_gather = False
    runner.require_mlp_sync = False
    runner.is_encoder_decoder = False
    runner.enable_two_batch_overlap = False
    runner.record_nolora_graph = False
    runner._verify_logits_processor = None
    runner.attention_variant_sizes = None
    runner.attention_graph_variants = (
        variant_cls(interval=(1024, 8192))
        if variant
        else None
    )
    runner.model_runner = types.SimpleNamespace(
        model=object(),
        spec_algorithm=types.SimpleNamespace(is_ngram=lambda: False),
    )
    globals_ = {
        "dataclasses": dataclasses,
        "ShapeKey": key_cls,
        "megakernel_can_run_graph": lambda model, batch: True,
        "torch": types.SimpleNamespace(all=bool),
    }
    for name in (
        "can_run_graph", "_capture_graph_size", "_resolve_attention_variant",
        "_attention_varies_at", "_make_graph_key", "_with_logits_variant",
        "_resolve_lora_variant", "_resolve_logits_variant",
    ):
        if not native:
            method = function_from_file(RUNNER, name, globals_.copy())
            setattr(runner, name, method.__get__(runner, type(runner)))
    if not native:
        runner._pad_to_bucket = function_from_file(
            BASE_RUNNER, "_pad_to_bucket", {"bisect": __import__("bisect")}
        ).__get__(runner, type(runner))
    runner.backend = backend
    return runner, backend


def graph_batch(raw_bs):
    batch = forward_batch([4096] * raw_bs, batch=raw_bs)
    batch.replace_embeds = None
    batch.spec_info = None
    batch.beam = None
    batch.ragged_verify_layout = None
    batch.can_run_tbo = True
    batch.can_run_decode_cuda_graph = True
    batch.encoder_lens = None
    batch.input_ids = None
    batch.input_embeds = None
    batch.lora_ids = None
    return batch


class FoundryProtocolStub:
    class Unsupported(Exception):
        def __init__(self, step, reason, quiet=True, inherited=False):
            super().__init__(reason)
            self.step = step
            self.reason = reason
            self.quiet = quiet
            self.inherited = inherited

    def __init__(self):
        self.activations = []
        self.deactivations = []
        self.validation_calls = []

    def activate(self, *, mode, config_path):
        self.activations.append((mode, config_path))
        raise self.Unsupported(
            step="activate", reason="stub-unsupported", quiet=True, inherited=False
        )

    def validate_resolved_server_args(self, server_args):
        self.validation_calls.append(server_args)
        return None

    def deactivate(self, *, step, reason, quiet):
        self.deactivations.append((step, reason, quiet))


class SelectAndConfigTest(CustomTestCase):
    def make_fb(self, lengths=None, **kwargs):
        return forward_batch(lengths, **kwargs)

    def test_disabled_interval_does_not_enable_or_probe_persistence(self):
        config, backend, calls, _ = FactoryHarness.factory(None)
        # Disabled means no new topology probe and no persistence lookup.
        self.assertEqual(calls, [])
        obj = config(backend, "decode", 1)
        self.assertIsNone(obj)
        backend.parallel_reader.assert_not_called()

    def test_explicit_interval_and_cohort_boundaries(self):
        policy = variants_storage.Fp4MxLongGraphVariants(interval=(1024, 8192))
        self.assertEqual(policy.capture_batch_sizes, frozenset({8}))
        self.assertEqual(policy.capture_labels, (policy.default_label, policy.fast_label))
        self.assertTrue(policy.require_capture_admission)
        self.assertEqual(policy.select_with_bucket(self.make_fb(), 8), policy.fast_label)
        # Ordinary protocol without bucket context must never produce a fast graph.
        self.assertEqual(policy.select(self.make_fb()), policy.default_label)
        for row in ([64] + [8192] * 7, [8193] + [8192] * 7):
            with self.subTest(mixed_or_out_of_scope=row):
                self.assertEqual(policy.select_with_bucket(self.make_fb(row), 8), policy.default_label)

    def test_missing_and_wrong_metadata_falls_back_without_item_reads(self):
        policy = variants_storage.Fp4MxLongGraphVariants(interval=(128, 8192))
        cases = [
            4, 7, 9,
            {"batch_size": 4},
            {"spec_info": object()},
            {"mode": DecodeMode(False)},
            {"lengths": None},
            {"lengths": CpuLengths([8192] * 8, device_type="cuda", ndim=1)},
            {"lengths": CpuLengths([8192] * 8, dtype="torch.int32", ndim=1)},
            {"lengths": CpuLengths([8192] * 8, ndim=2)},
            {"lengths": CpuLengths([8192] * 7, ndim=1)},
            {"lengths": CpuLengths([], ndim=1)},
        ]
        for case in cases:
            with self.subTest(case=str(case)):
                if isinstance(case, int):
                    result = policy.select_with_bucket(self.make_fb(batch=case), case)
                elif "lengths" in case:
                    fb = self.make_fb()
                    fb.seq_lens_cpu = case["lengths"]
                    result = policy.select_with_bucket(fb, 8)
                else:
                    result = policy.select_with_bucket(self.make_fb(**case), 8)
                self.assertEqual(result, policy.default_label)
        self.assertEqual(policy.select_with_bucket(self.make_fb(batch=8), 7), policy.default_label)
        self.assertEqual(policy.select_with_bucket(self.make_fb(batch=7), 8), policy.default_label)

    def test_range_validation_and_parser_defaults(self):
        fn = variants_storage.validate_fp4_mx_decode_seq_len_range
        self.assertIsNone(fn(None))
        self.assertEqual(fn([1024, 8192]), (1024, 8192))
        self.assertEqual(fn((1, 1)), (1, 1))
        for bad in ([8192], [8192, 1024, 8192], [0, 8192], [-1, 8192], [128, 64], [True, 8192], ["8000", 8192]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    fn(bad)
        with self.assertRaises(ValueError):
            variants_storage.Fp4MxLongGraphVariants(interval=None)

    def test_cli_field_is_wired_to_real_derived_argparse(self):
        arg_utils = import_source(
            "python/sglang/srt/arg_groups/arg_utils.py",
            "arg_utils_for_fp4mx_test",
            before_import=install_dependency_stubs,
        )
        # Read the shape of the new server annotation, without approximating argparse.
        tree = ast.parse(Path(source_file(EXEC_FIELDS)).read_text())
        declaration = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == FLAG
        )
        self.assertIsInstance(declaration.value, ast.Constant)
        self.assertIsNone(declaration.value.value)
        self.assertIn("Optional[List[int]]", ast.unparse(declaration.annotation))
        metadata_call = next(
            node for node in ast.walk(declaration.annotation)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "Arg"
        )
        nargs = next(
            ast.literal_eval(keyword.value)
            for keyword in metadata_call.keywords if keyword.arg == "nargs"
        )
        self.assertEqual(nargs, 2)
        self.assertIn("forward_batch.seq_lens_cpu", ast.unparse(declaration.annotation))

        @dataclasses.dataclass
        class TestConfig:
            triton_attention_fp4_mx_long_decode_seq_len_range: Optional[list[int]] = None

        TestConfig.__annotations__[FLAG] = __import__("typing").Annotated[
            Optional[list[int]],
            arg_utils.Arg(help="two inclusive current sequence lengths", nargs=2),
        ]
        parser = argparse.ArgumentParser()
        arg_utils.add_cli_args_from_dataclass(parser, TestConfig)
        default = parser.parse_args([])
        self.assertIsNone(getattr(default, FLAG))
        flag_cli = "--" + FLAG.replace("_", "-")
        parsed = parser.parse_args([flag_cli, "4096", "8192"])
        self.assertEqual(getattr(parsed, FLAG), [4096, 8192])
        for argv in ([flag_cli, "8192"], [flag_cli, "128", "256", "8192"], [flag_cli, "no", "8192"]):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit):
                    parser.parse_args(argv)

    def test_kernel_post_init_and_field_order(self):
        post_init = function_from_file(
            EXEC_FIELDS,
            "__post_init__",
            {"validate_fp4_mx_decode_seq_len_range": variants_storage.validate_fp4_mx_decode_seq_len_range},
        )
        cfg = types.SimpleNamespace(**{FLAG: (4096, 8192)})
        post_init(cfg)
        self.assertEqual(cfg.triton_attention_fp4_mx_long_decode_seq_len_range, [4096, 8192])
        for bad in ([8192], [0, 10], [9000, 8000], [True, 8192]):
            with self.subTest(bad=bad):
                cfg = types.SimpleNamespace(**{FLAG: bad})
                with self.assertRaises(ValueError):
                    post_init(cfg)

        tree = ast.parse(Path(source_file("python/sglang/srt/arg_groups/field_order.py")).read_text())
        assignment = next(
            n for n in tree.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "POSITIONAL_FIELD_ORDER" for t in n.targets)
        )
        order = ast.literal_eval(assignment.value)
        self.assertIn(FLAG, order)
        self.assertGreater(order.index(FLAG), order.index("triton_attention_split_tile_size"))

    def test_factory_requires_supported_scope_and_plain_one_token_decode(self):
        config, backend, _, adapter = FactoryHarness.factory((1024, 8192))
        for mode, width in (("target_verify", 1), ("decode", 0)):
            with self.subTest(mode=mode, width=width):
                self.assertIsNone(config(backend, mode, width))
        with mock.patch.dict(sys.modules, foundry_import_namespace(adapter)):
            self.assertIsNotNone(config(backend, "decode", 1))

    def test_tp_greater_than_one_keeps_original_graph_behavior(self):
        for tp_size in (2, 4):
            with self.subTest(tp_size=tp_size):
                config, backend, _, _ = FactoryHarness.factory(
                    (1024, 8192), tp_size=tp_size
                )
                self.assertIsNone(config(backend, "decode", 1))
                backend.parallel_reader.assert_called_once()

    def test_full_scope_gate_uses_only_existing_layer_predicate(self):
        backend = FactoryHarness.backend()
        self.assertTrue(backend._fp4_mx_scope_is_supported())

    def test_foundry_gate_falls_back_without_changing_global_restore(self):
        config, backend, calls, adapter = FactoryHarness.factory((1024, 8192), foundry=True)
        with mock.patch.dict(sys.modules, foundry_import_namespace(adapter)):
            obj = config(backend, "decode", 1)
        self.assertIsNone(obj)
        self.assertEqual(calls, ["get_foundry_adapter"])


    def test_positional_field_order_preserves_base_602_and_appends(self):
        source = subprocess.run(
            [
                "git",
                "show",
                f"{BASE_COMMIT}:python/sglang/srt/arg_groups/field_order.py",
            ],
            cwd=source_root(),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        original = _field_order(source)
        current = _field_order(
            Path(
                source_file("python/sglang/srt/arg_groups/field_order.py")
            ).read_text()
        )
        self.assertEqual(len(original), 602)
        self.assertEqual(
            hashlib.sha256("\0".join(original).encode()).hexdigest(),
            BASE_ORDER_SHA256,
        )
        self.assertEqual(current[:602], original)
        self.assertEqual(current[602:], [FLAG])
        self.assertEqual(current.index("flashinfer_mla_disable_ragged"), 231)
        self.assertEqual(
            current.index("disaggregation_decode_radix_cache_prompt_only"), 601
        )

    def test_server_args_hook_rejects_bad_intervals_and_preserves_none(self):
        hook = function_from_file(SERVER_ARGS, "__post_init__")

        for raw, expected in (
            (None, None),
            ([4096, 8192], [4096, 8192]),
            ((4096, 8192), [4096, 8192]),
        ):
            owner = types.SimpleNamespace(**{FLAG: raw})
            hook(owner)
            self.assertEqual(getattr(owner, FLAG), expected)

        for bad in (
            [8192],
            [1024, 8192, 16384],
            [0, 8192],
            [-1, 8192],
            [8500, 8000],
            [True, 8000],
            [8192, True],
            ["8000", 8192],
            [4096.0, 8192],
            "8000",
            {"low": 4096, "high": 8192},
        ):
            with self.subTest(invalid=bad):
                owner = types.SimpleNamespace(**{FLAG: bad})
                with self.assertRaises(ValueError):
                    hook(owner)

    def test_padding_admission_requires_real_key_at_actual_bucket(self):
        default = variants_storage.FP4MX_DEFAULT_GRAPH_LABEL
        fast = variants_storage.FP4MX_LONG_PIPELINE_GRAPH_LABEL
        available = [(4, None), (8, default), (8, fast)]

        small, small_backend = make_decode_control(3, available)
        self.assertTrue(small.can_run_graph(graph_batch(3)))
        self.assertEqual(small_backend.queries[-1].size, 4)
        self.assertIsNone(small_backend.queries[-1].attention_variant)

        tail, tail_backend = make_decode_control(7, available)
        self.assertTrue(tail.can_run_graph(graph_batch(7)))
        actual = tail_backend.queries[-1]
        self.assertEqual(actual.size, 8)
        self.assertEqual(actual.attention_variant, default)
        self.assertEqual(
            tail._resolve_attention_variant(graph_batch(7), 8), default
        )

    def test_disable_padding_and_ordinary_policy_remain_unchanged(self):
        exact, backend = make_decode_control(
            3, [(4, None)], disable_padding=True
        )
        self.assertFalse(exact.can_run_graph(graph_batch(3)))
        self.assertEqual(backend.queries[-1].size, 3)

        ordinary, ordinary_backend = make_decode_control(3, [], variant=False)
        self.assertTrue(ordinary.can_run_graph(graph_batch(3)))
        self.assertEqual(ordinary_backend.queries, [])

    def test_cohort_fast_default_fallback_and_all_missing_rejection(self):
        default = variants_storage.FP4MX_DEFAULT_GRAPH_LABEL
        fast = variants_storage.FP4MX_LONG_PIPELINE_GRAPH_LABEL

        runner, backend = make_decode_control(
            8, [(4, None), (8, default), (8, fast)]
        )
        self.assertTrue(runner.can_run_graph(graph_batch(8)))
        self.assertEqual(backend.queries[-1].attention_variant, fast)

        runner, backend = make_decode_control(8, [(4, None), (8, default)])
        self.assertTrue(runner.can_run_graph(graph_batch(8)))
        self.assertEqual(backend.queries[0].attention_variant, fast)
        self.assertEqual(backend.queries[-1].attention_variant, default)
        self.assertEqual(backend.queries[-1].size, 8)
        self.assertIsNotNone(backend.queries[-1].attention_variant)
        self.assertEqual(
            runner._resolve_attention_variant(graph_batch(8), 8), default
        )

        for raw in (7, 8):
            with self.subTest(all_missing=raw):
                runner, backend = make_decode_control(raw, [(4, None)])
                self.assertFalse(runner.can_run_graph(graph_batch(raw)))
                self.assertTrue(all(key.size == 8 for key in backend.queries))
                self.assertIsNone(
                    runner._resolve_attention_variant(graph_batch(raw), 8)
                )

    def test_real_foundry_adapter_retains_mode_and_noop_is_not_rejected(self):
        module = import_source(FOUNDRY, "sglang.srt.utils.foundry_adapter")
        api = FoundryProtocolStub()
        retained = module._FoundryAdapterReal(
            api=api, mode="load", config_path=None
        )
        self.assertIs(type(retained), module._FoundryAdapterReal)
        self.assertFalse(retained.enabled)
        self.assertEqual(retained.mode, "load")
        self.assertEqual(api.activations, [("load", None)])
        self.assertEqual(api.deactivations[0][0], "activate")

        config, backend, _, _ = FactoryHarness.factory((1024, 8192))
        with mock.patch.dict(
            sys.modules, foundry_import_namespace(module)
        ), mock.patch.object(module, "get_foundry_adapter", return_value=retained):
            self.assertIsNone(config(backend, "decode", 1))

        noop = module.FoundryAdapter()
        config, backend, _, _ = FactoryHarness.factory((1024, 8192))
        with mock.patch.dict(
            sys.modules, foundry_import_namespace(module)
        ), mock.patch.object(module, "get_foundry_adapter", return_value=noop):
            result = config(backend, "decode", 1)
        self.assertIsInstance(result, variants_storage.Fp4MxLongGraphVariants)
        self.assertIs(noop.mode, None)
        self.assertIs(
            noop.capture_one(
                shape_key=None, forward_fn=None, pool=None, stream=None
            ),
            None,
        )
        self.assertIs(module._active, module._NOOP)
        self.assertIs(module._active.mode, None)


class CaptureOptionTest(CustomTestCase):
    def test_readonly_capture_mapping_warmup_recording_and_replay(self):
        g = {
            "get_is_capture_mode": lambda: self.capture,
            "get_capture_attention_variant": lambda: self.label,
            "FP4MX_LONG_PIPELINE_GRAPH_LABEL": variants_storage.FP4MX_LONG_PIPELINE_GRAPH_LABEL,
        }
        kwargs = function_from_file(BACKEND, "_fp4_mx_capture_stage1_kwargs", g)
        self.label = variants_storage.FP4MX_LONG_PIPELINE_GRAPH_LABEL
        for self.capture in (True, False):
            for label in (variants_storage.FP4MX_LONG_PIPELINE_GRAPH_LABEL, variants_storage.FP4MX_DEFAULT_GRAPH_LABEL, "other"):
                self.label = label
                with self.subTest(capture=self.capture, label=label):
                    expected = {"grouped_stage1_num_stages_override": 1} if self.capture and label == variants_storage.FP4MX_LONG_PIPELINE_GRAPH_LABEL else {}
                    self.assertEqual(kwargs(), expected)

    def test_no_setter_or_state_leak_for_unknown_or_failed_lookup(self):
        tree = ast.parse(Path(source_file(BACKEND)).read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_fp4_mx_capture_stage1_kwargs")
        self.assertNotIn("_set_capture_attention_variant", ast.unparse(fn))
        self.assertEqual(function_from_file(BACKEND, "_fp4_mx_capture_stage1_kwargs", {"get_is_capture_mode": lambda: False, "get_capture_attention_variant": lambda: (_ for _ in ()).throw(RuntimeError("must not be called"))})(), {})


def _server_args_module_contract():
    """Run only with the installed framework, without model resolution/server launch."""
    from sglang.srt.server_args import ServerArgs

    expected_last = "disaggregation_decode_radix_cache_prompt_only"
    fields = list(ServerArgs.__struct_fields__)
    assert len(fields) == 603, fields[-3:]
    assert fields[602] == FLAG, fields[-3:]
    assert fields[601] == expected_last, fields[-3:]
    assert fields.index("flashinfer_mla_disable_ragged") == 231

    # These unresolved sentinel strings exercise actual positional ownership of
    # all old slots, not a SimpleNamespace or a serialized-name approximation.
    sentinels = [f"base-positional-value-{index}" for index in range(602)]
    bound = ServerArgs(*sentinels)
    assert type(bound) is ServerArgs
    for index, name in enumerate(fields[:602]):
        assert getattr(bound, name) == sentinels[index], (index, name)
    assert getattr(bound, FLAG) is None

    model_path = "/tmp/unused-model-for-constructor-only"
    for bad in (
        [8192], [1024, 8192, 16384], [0, 8192], [-1, 8192],
        [8500, 8000], [True, 8000], [8192, True], ["8000", 8192],
        [4096.0, 8192], "8000", {"low": 4096, "high": 8192},
    ):
        try:
            ServerArgs(model_path=model_path, **{FLAG: bad})
        except ValueError as excited:
            expected_flag = "--" + FLAG.replace("_", "-")
            assert expected_flag in str(excited), (expected_flag, str(excited))
        else:
            raise AssertionError(f"real ServerArgs unexpectedly accepted {bad!r}")

    valid = ServerArgs(
        model_path=model_path, **{FLAG: (4096, 8192)}
    )
    assert getattr(valid, FLAG) == [4096, 8192]
    unset = ServerArgs(model_path=model_path)
    assert getattr(unset, FLAG) is None
    # Deliberately do not call resolve_once or initialize a model/server.
    print("module-contract ServerArgs: positional_prefix+constructor_validation=PASS")


def _foundry_module_contract():
    from sglang.srt.runtime_context import get_context
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.utils.foundry_adapter import _FoundryAdapterReal
    from sglang.srt.utils import foundry_adapter

    api = FoundryProtocolStub()
    retained = _FoundryAdapterReal(api=api, mode="load", config_path=None)
    retained.validate_resolved_server_args(None)
    assert retained.enabled is False
    assert retained.mode == "load"
    assert api.activations == [("load", None)]
    assert api.deactivations == [("activate", "stub-unsupported", True)]
    assert api.validation_calls == []

    import torch


    # Metadata-only profile with the required real torch dtype. The capability
    # probe is intercepted so this never needs a live device or a scope bypass.
    fixture = FactoryHarness.backend()
    fixture.model_runner.model_config.dtype = torch.bfloat16
    fixture.token_to_kv_pool.layer_router = fixture.kv_layers
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    backend.__dict__.update(vars(fixture))
    backend.__dict__.pop("_is_fp4_mx_block16_layer", None)
    backend._fp4_mx_scope_is_supported = types.MethodType(
        TritonAttnBackend._fp4_mx_scope_is_supported, backend
    )

    with mock.patch.object(
        torch.cuda, "get_device_capability", return_value=(12, 0)
    ) as capability_probe, get_context().override_server_args(
        triton_attention_fp4_mx_long_decode_seq_len_range=[4096, 8192],
        tp_size=1,
    ):
        with mock.patch.object(
            foundry_adapter, "get_foundry_adapter", return_value=retained
        ):
            selected = backend.get_decode_graph_variants(ForwardMode.DECODE, 1)
            assert selected is None

        noop = foundry_adapter.FoundryAdapter()
        with mock.patch.object(
            foundry_adapter, "get_foundry_adapter", return_value=noop
        ):
            selected = backend.get_decode_graph_variants(ForwardMode.DECODE, 1)
            assert selected is not None
            assert selected.interval == (4096, 8192)
            assert getattr(selected, "fast_label") == "fp4_mx_n64_stage1"
            assert noop.capture_one(
                shape_key=None, forward_fn=None, pool=None, stream=None
            ) is None
        assert capability_probe.call_count == 2

    assert foundry_adapter._active.mode is None
    print("module-contract Foundry: retained-mode_rejected+ordinary_noop_allowed=PASS")


def _replay_module_contract():
    module = importlib.import_module(
        "sglang.srt.model_executor.runner.decode_cuda_graph_runner"
    )
    default = "fp4_mx_default"
    fast = "fp4_mx_n64_stage1"
    # Only the unrelated per-model megakernel capability check is isolated;
    # these cases inspect real imported runner methods and graph-key semantics.
    with mock.patch.object(module, "megakernel_can_run_graph", return_value=True):
        runner, backend = make_decode_control(
            3, [(4, None), (8, default)], native=True
        )
        assert runner.can_run_graph(graph_batch(3))
        assert backend.queries[-1].size == 4
        assert backend.queries[-1].attention_variant is None

        runner, backend = make_decode_control(
            7, [(4, None), (8, default), (8, fast)], native=True
        )
        assert runner.can_run_graph(graph_batch(7))
        assert backend.queries[-1].size == 8
        assert backend.queries[-1].attention_variant == default

        runner, backend = make_decode_control(
            8, [(4, None), (8, default)], native=True
        )
        assert runner.can_run_graph(graph_batch(8))
        assert backend.queries[0].attention_variant == fast
        assert backend.queries[-1].attention_variant == default

        for raw in (7, 8):
            runner, backend = make_decode_control(raw, [(4, None)], native=True)
            assert not runner.can_run_graph(graph_batch(raw))
            assert all(key.size == 8 for key in backend.queries)

        runner, backend = make_decode_control(
            3, [(4, None)], native=True, disable_padding=True
        )
        assert not runner.can_run_graph(graph_batch(3))

        runner, backend = make_decode_control(
            3, [], native=True, variant=False
        )
        assert runner.can_run_graph(graph_batch(3))
        assert backend.queries == []
    print("module-contract runner: padded_default+missing+eager+disable_padding=PASS")


def _run_module_contract(groups):
    contracts = {
        "server_args": _server_args_module_contract,
        "foundry": _foundry_module_contract,
        "replay": _replay_module_contract,
    }
    if not groups:
        raise ValueError("choose server_args, foundry or replay")
    for group in groups:
        contracts[group]()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--module-contract":
        _run_module_contract(sys.argv[2:] or list(("server_args", "foundry", "replay")))
    else:
        unittest.main()
