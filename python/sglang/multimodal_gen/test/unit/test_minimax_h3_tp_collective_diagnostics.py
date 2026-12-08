# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 same-host collective diagnostics, without loading a model."""

from types import SimpleNamespace

import pytest

from sglang.multimodal_gen.configs.pipeline_configs import minimax_h3 as module


@pytest.mark.parametrize(
    "tp_size,nnodes,shm_disabled,warn",
    [
        (2, 1, "1", True),
        (2, 1, "true", True),
        (1, 1, "1", False),
        (2, 2, "1", False),
        (2, 1, None, False),
        (2, 1, "0", False),
    ],
)
def test_tp_collective_configuration_diagnostics(
    monkeypatch, tp_size, nnodes, shm_disabled, warn
):
    if shm_disabled is None:
        monkeypatch.delenv("NCCL_SHM_DISABLE", raising=False)
    else:
        monkeypatch.setenv("NCCL_SHM_DISABLE", shm_disabled)
    messages = []
    monkeypatch.setattr(module.logger, "warning", messages.append)
    config = module.MiniMaxH3PipelineConfig()
    # Stop immediately after the transport check, before selecting a backend.
    monkeypatch.setattr(config, "resolve_transformer_attention_backend", lambda _: None)
    args = SimpleNamespace(
        tp_size=tp_size,
        nnodes=nnodes,
        performance_mode="speed",
        ring_degree=1,
    )

    config.validate_server_args(args)

    assert len(messages) == int(warn)
    if warn:
        assert "NCCL_SHM_DISABLE" in messages[0]
        assert "NET/Socket" in messages[0]


def test_tp_collective_diagnostic_accepts_minimal_args(monkeypatch):
    monkeypatch.setenv("NCCL_SHM_DISABLE", "1")
    messages = []
    monkeypatch.setattr(module.logger, "warning", messages.append)

    module._warn_if_tp_disables_shm(SimpleNamespace())

    assert messages == []
