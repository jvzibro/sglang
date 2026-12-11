"""Stdlib-only source and metadata test helpers. No torch/CUDA/msgspec imports."""

from __future__ import annotations

import ast
import copy
import dataclasses
import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


class _StubStruct:
    """Enough struct support for annotations, not a msgspec implementation."""

    def __init_subclass__(cls, **kwargs):
        return

    def __init__(self, *args, **kwargs):
        names = []
        for base in reversed(type(self).__mro__):
            names.extend(getattr(base, "__annotations__", {}))
        if len(args) > len(names) or any(name not in names for name in kwargs):
            raise TypeError("invalid Struct metadata test arguments")
        for name in names:
            if hasattr(type(self), name):
                setattr(self, name, getattr(type(self), name))
        for name, value in zip(names, args):
            setattr(self, name, value)
        for name, value in kwargs.items():
            setattr(self, name, value)


def install_dependency_stubs() -> None:
    # Install metadata-only stubs ONLY when the real dependencies are absent.
    # A source-local test must not replace a running framework's real
    # msgspec.Struct (including its __struct_fields__ metadata) or its submodules.
    if sys.modules.get("msgspec") is None and importlib.util.find_spec("msgspec") is None:
        message = sys.modules.get("msgspec")
        if message is None:
            message = types.ModuleType("msgspec")
            sys.modules["msgspec"] = message
        message.Struct = _StubStruct
        if not hasattr(message, "NODEFAULT"):
            message.NODEFAULT = object()
        def field_info(cls):
            if dataclasses.is_dataclass(cls):
                return dataclasses.fields(cls)
            if not issubclass(cls, _StubStruct):
                raise TypeError("not a Struct or dataclass")
            records = []
            for owner in reversed(cls.__mro__):
                for name, type_ in getattr(owner, "__annotations__", {}).items():
                    default = getattr(cls, name, message.NODEFAULT)
                    records.append(
                        types.SimpleNamespace(
                            name=name, type=type_, default=default,
                            default_factory=message.NODEFAULT,
                        )
                    )
            return records

        message.__path__ = []
        message.structs = types.ModuleType("msgspec.structs")
        message.structs.__path__ = []
        message.structs.fields = field_info
        sys.modules["msgspec.structs"] = message.structs
    if sys.modules.get("orjson") is None and importlib.util.find_spec("orjson") is None:
        sys.modules.setdefault("orjson", types.ModuleType("orjson"))


def register_cpu_ci(est_time, suite):
    """Call the real lightweight registration function without importing sglang."""
    function_from_file("python/sglang/test/ci/ci_register.py", "register_cpu_ci")(
        est_time=est_time, suite=suite
    )


def source_root() -> Path:
    return ROOT


def node_named(tree, kind, name):
    for node in ast.walk(tree):
        if isinstance(node, kind) and getattr(node, "name", None) == name:
            return node
    raise AssertionError(f"cannot locate {kind.__name__} {name}")


def function_from_file(path: str, name: str, globals_=None):
    filename = source_file(path)
    tree = ast.parse(Path(filename).read_text(encoding="utf-8"), filename=path)
    node = copy.deepcopy(node_named(tree, ast.FunctionDef, name))
    node.returns = None
    for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
        arg.annotation = None
    for arg in (node.args.vararg, node.args.kwarg):
        if arg is not None:
            arg.annotation = None
    namespace = {} if globals_ is None else globals_.copy()
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), filename=path, mode="exec"),
        namespace,
    )
    return namespace[name]


def class_from_file(path: str, name: str, globals_=None):
    filename = source_file(path)
    tree = ast.parse(Path(filename).read_text(encoding="utf-8"), filename=path)
    node = node_named(tree, ast.ClassDef, name)
    namespace = {} if globals_ is None else globals_.copy()
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), filename=path, mode="exec"),
        namespace,
    )
    return namespace[name]


def source_file(relative: str) -> str:
    return str(source_root() / relative)


def import_source(relative: str, module_name: str, before_import=None):
    if before_import is not None:
        before_import()
    full_name = module_name
    spec = importlib.util.spec_from_file_location(full_name, source_file(relative))
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


class Device:
    type = "cpu"
    index = 0


def custom_test_case_base():
    """Load the real CustomTestCase definition without its heavy imports.

    This is only the CPU unittest lifecycle. No server or runtime locator is invoked.
    Importing test_utils itself would require unavailable torch/numpy/PIL packages.
    """
    return class_from_file(
        "python/sglang/test/test_utils.py",
        "CustomTestCase",
        {
            "unittest": __import__("unittest"),
            "subprocess": __import__("subprocess"),
            "retry": lambda function, max_retry=0: function(),
            "is_in_ci": lambda: False,
            "_wait_for_gpu_idle_in_ci": lambda: None,
            "_install_ci_engine_offline_hook": lambda: None,
            "start_subprocess_fail_fast_watcher": lambda _: None,
            "envs": type(
                "_TestEnv",
                (),
                {"SGLANG_TEST_MAX_RETRY": type("_Value", (), {"get": staticmethod(lambda: None)})},
            )(),
        },
    )


class MetaTensor:
    """Metadata-only tensor stand-in; never stores or returns tensor elements."""

    def __init__(
        self,
        shape,
        dtype,
        stride=None,
        *,
        payload=None,
        device=None,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self._stride = stride or (1,) * self.ndim
        self._payload = payload
        self.data = None
        self.device = device or Device()

    def numel(self):
        total = 1
        for extent in self.shape:
            total *= extent
        return total

    def stride(self, dim=None):
        return self._stride if dim is None else self._stride[dim]

    def data_ptr(self):
        return 64

    def reshape(self, *shape):
        return MetaTensor(
            shape, self.dtype, (6144, 128, 1), payload=self._payload, device=self.device
        )

    def view(self, *shape):
        return MetaTensor(
            shape, self.dtype, (6144, 128, 1), payload=self._payload, device=self.device
        )


class CpuLengths:
    """Scalar host mirror only. It raises if implementation tries data access."""

    def __init__(self, values=(), *, dtype="torch.int64", device_type="cpu", ndim=1):
        self.values = list(values)
        self.dtype = dtype
        self.device = Device()
        self.device.type = device_type
        self._ndim = ndim
        self.item_calls = 0
        self.cpu_calls = 0
        self.tolist_calls = 0

    def dim(self):
        return self._ndim

    def numel(self):
        return len(self.values)

    def __iter__(self):
        if self.device.type != "cpu":
            raise RuntimeError("attempted iteration of non-CPU mirror")
        return iter(self.values)

    def item(self):
        self.item_calls += 1
        raise RuntimeError("unexpected GPU .item() read")

    def cpu(self):
        self.cpu_calls += 1
        raise RuntimeError("unexpected CPU transfer")

    def tolist(self):
        self.tolist_calls += 1
        raise RuntimeError("unexpected tolist() metadata read")


class DecodeMode:
    def __init__(self, decode=True):
        self.decode = decode

    def is_decode(self):
        return self.decode


class FakeGraphBackend:
    def __init__(self, available):
        self.available = set(available)
        self.calls = []

    def can_run(self, forward_batch, key):
        self.calls.append(key)
        return key.attention_variant in self.available


def find_arg(tree, name):
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call) and name in ast.unparse(node)]


def native_sequence(n=8, lower=4096, upper=8192):
    return [lower + (upper - lower) * i // (n - 1) for i in range(n)]


def validate_flags(fields):
    """Statically ensure no forbidden runtime operation is used by an AST subtree."""
    forbidden = {"item", "cpu", "tolist", "sum", "max"}
    touched = []
    for node in ast.walk(fields):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in forbidden and ast.unparse(node.func.value) in {
                "seq_lens",
                "forward_batch.seq_lens",
                "seq_lens_cpu",
                "lengths",
            }:
                touched.append(node.func.attr)
    return touched
