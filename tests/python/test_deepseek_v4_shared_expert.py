# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit and real-NPU tests for DeepSeek-V4 shared-expert stream overlap."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python import npu_streams
from xllm.python.models import deepseek_v4


def _npu_ready() -> bool:
    try:
        return torch.npu.is_available()
    except Exception:  # noqa: BLE001
        return False


class _FakeEvent:
    def __init__(self, log: list[tuple[str, str]]) -> None:
        self.log = log

    def record(self, stream: object) -> None:
        self.log.append(("record", getattr(stream, "name", str(stream))))


class _FakeStream:
    def __init__(self, name: str, log: list[tuple[str, str]]) -> None:
        self.name = name
        self.log = log

    def wait_event(self, _event: object) -> None:
        self.log.append(("wait", self.name))


def test_shared_expert_overlap_fork_join_order_and_gate() -> None:
    """Verify start-event -> side-stream -> done-event -> main-stream wait order."""
    log: list[tuple[str, str]] = []
    main_stream = _FakeStream("main", log)
    side_stream = _FakeStream("shared", log)
    active_stream = [main_stream]

    @contextmanager
    def _use_stream(stream: _FakeStream):
        prev = active_stream[0]
        active_stream[0] = stream
        try:
            yield
        finally:
            active_stream[0] = prev

    fake_npu = SimpleNamespace(
        Event=lambda: _FakeEvent(log),
        current_stream=lambda: active_stream[0],
        stream=_use_stream,
    )

    moe = deepseek_v4.DeepseekV4MoE.__new__(deepseek_v4.DeepseekV4MoE)
    nn.Module.__init__(moe)
    moe.cfg = SimpleNamespace(n_shared_experts=1)
    moe._shared_expert_overlap_enabled = True
    moe._shared_expert_start_event = None
    moe._shared_expert_done_event = None
    moe.shared_expert_gate_is_loaded = True
    moe.shared_expert_gate = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        moe.shared_expert_gate.weight.fill_(0.5)

    def _fake_shared(x: torch.Tensor) -> torch.Tensor:
        log.append(("shared_run", active_stream[0].name))
        return x * 2.0

    moe.shared_experts = _fake_shared
    hidden = torch.ones(2, 4)

    with (
        patch.object(torch, "npu", fake_npu, create=True),
        patch.object(deepseek_v4, "shared_expert_stream", return_value=side_stream),
    ):
        state = moe._launch_shared_expert_overlap(hidden)
        log.append(("routed_run", active_stream[0].name))
        out = moe._finish_shared_expert_overlap(state)

    expected = torch.sigmoid(moe.shared_expert_gate(hidden)) * (hidden * 2.0)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    assert log == [
        ("record", "main"),
        ("wait", "shared"),
        ("shared_run", "shared"),
        ("record", "shared"),
        ("routed_run", "main"),
        ("wait", "main"),
    ]


def test_shared_expert_stream_cache_and_release() -> None:
    """Verify per-device caching and release in xllm.python.npu_streams."""
    created: list[object] = []

    class _DummyStream:
        def __init__(self, device: torch.device) -> None:
            self.device = device
            created.append(self)

    dev = torch.device("cpu", 0)
    with patch.object(torch, "npu", SimpleNamespace(Stream=_DummyStream), create=True):
        s1 = npu_streams.shared_expert_stream(dev)
        s2 = npu_streams.shared_expert_stream(dev)
        assert s1 is s2
        assert len(created) == 1
        npu_streams.release_shared_expert_stream(dev)
        s3 = npu_streams.shared_expert_stream(dev)
        assert s3 is not s1
        assert len(created) == 2
        npu_streams.release_shared_expert_stream(dev)


@pytest.mark.skipif(not _npu_ready(), reason="Ascend NPU is unavailable")
@pytest.mark.parametrize("use_graph", [False, True])
def test_npu_shared_expert_overlap_matches_serial_bit_exact(use_graph: bool) -> None:
    """Verify real NPU eager and ACLGraph shared-expert overlap is bitwise exact."""
    device = torch.device("npu:0")
    torch.manual_seed(2026)
    moe = deepseek_v4.DeepseekV4MoE.__new__(deepseek_v4.DeepseekV4MoE)
    nn.Module.__init__(moe)
    moe.cfg = SimpleNamespace(n_shared_experts=1)
    moe._shared_expert_overlap_enabled = True
    moe._shared_expert_start_event = None
    moe._shared_expert_done_event = None
    moe.shared_expert_gate_is_loaded = True
    moe.shared_expert_gate = nn.Linear(256, 1, bias=False, dtype=torch.bfloat16, device=device)
    w_gu = torch.randn(256, 512, dtype=torch.bfloat16, device=device) * 0.05
    w_down = torch.randn(256, 256, dtype=torch.bfloat16, device=device) * 0.05
    w_routed = torch.randn(256, 256, dtype=torch.bfloat16, device=device) * 0.05

    def _shared(x: torch.Tensor) -> torch.Tensor:
        g, u = torch.matmul(x, w_gu).chunk(2, dim=-1)
        return torch.matmul(F.silu(g) * u, w_down)

    moe.shared_experts = _shared
    hidden = torch.randn(16, 256, dtype=torch.bfloat16, device=device)

    serial = torch.matmul(hidden, w_routed) + moe._run_gated_shared_experts(hidden)

    def _overlapped() -> torch.Tensor:
        state = moe._launch_shared_expert_overlap(hidden)
        routed = torch.matmul(hidden, w_routed)
        shared = moe._finish_shared_expert_overlap(state)
        return routed + shared

    if not use_graph:
        actual = _overlapped()
    else:
        _ = _overlapped()
        torch.npu.synchronize()
        out_buf = torch.empty_like(serial)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            out_buf.copy_(_overlapped())
        graph.replay()
        actual = out_buf

    torch.npu.synchronize()
    torch.testing.assert_close(actual.cpu(), serial.cpu(), atol=0, rtol=0)
