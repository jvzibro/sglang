from types import SimpleNamespace

import pytest

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend


def test_fp4_decode_uses_raw_layer_view_and_stateless_scales():
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    backend.fp4_mx_block16_decode = True
    first = (object(), object(), object(), object())
    second = (object(), object(), object(), object())

    class ReadLayer:
        view_layer_id = 0

        def __init__(self, buffers):
            self.view = SimpleNamespace(get_raw_kv_buffer=lambda layer_id: buffers)

    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda layer_id: ReadLayer(first if layer_id == 0 else second)
        )
    )

    assert backend._decode_kv_tensors(SimpleNamespace(layer_id=0)) == first
    assert backend._decode_kv_tensors(SimpleNamespace(layer_id=1)) == second


def test_plain_decode_keeps_existing_reader():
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
    assert result[0] is k and result[1] is v
    assert result[2:] == (None, None)


@pytest.mark.parametrize(
    "name,use_mla,window_sub_pools,expected",
    [
        ("fp4_mx_block16", False, (), True),
        ("fp4_mx_block16", True, (), False),
        ("fp4_mx_block16", False, ("swa",), False),
        ("nvfp4", False, (), False),
    ],
)
def test_fp4_decode_fast_path_scope(name, use_mla, window_sub_pools, expected):
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    backend.use_mla = use_mla
    backend.runner_ids = SimpleNamespace(window_sub_pools=window_sub_pools)
    backend.token_to_kv_pool = SimpleNamespace(quant_method=SimpleNamespace(name=name))
    assert backend._uses_fp4_mx_block16_decode() is expected


def test_value_width_does_not_materialize_fp4_pool(monkeypatch):
    monkeypatch.setattr(
        "sglang.srt.layers.attention.triton_backend.mambaish_config", lambda _: None
    )
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    backend.fp4_mx_block16_decode = True
    backend.use_mla = False
    backend.sliding_window_size = None
    backend.runner_ids = SimpleNamespace(window_sub_pools=[])

    def reject_value_read(*args):
        raise AssertionError("value width must not cause full-pool dequantization")

    pool = SimpleNamespace(
        get_v_head_dim=lambda: 128,
        get_value_buffer=reject_value_read,
    )
    model = SimpleNamespace(
        token_to_kv_pool=pool,
        model_config=SimpleNamespace(
            v_head_dim=128,
            swa_v_head_dim=None,
            swa_head_dim=None,
        ),
    )
    assert backend._value_widths(model) == (128, ())
