# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from xllm.python import distributed
from xllm.python.layers.moe_parallel import TokenParallelLayout
from xllm.python.model_executor.forward_context import ForwardContext, forward_context


def test_token_parallel_layout_matmul_reduce_scatter_eligibility_and_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layout = TokenParallelLayout(num_tokens=6, tp_size=4, tp_rank=1)
    x = torch.randn(6, 256, dtype=torch.bfloat16)
    w_t = torch.randn(256, 512, dtype=torch.bfloat16)

    # CPU tensors are never eligible for NPU MMRS.
    assert not layout.can_matmul_reduce_scatter(x, w_t)

    # Explicit matmul_reduce_scatter pads rows to tp_size * shard_tokens and dispatches.
    captured: dict[str, object] = {}

    def _fake_mmrs(
        inp: torch.Tensor, weight: torch.Tensor, world_size: int, comm_mode: str, group_name: str
    ) -> torch.Tensor:
        captured["shape"] = tuple(inp.shape)
        captured["pad_tail"] = inp[6:].clone()
        captured["world_size"] = world_size
        captured["comm_mode"] = comm_mode
        captured["group_name"] = group_name
        return torch.matmul(inp[: layout.shard_tokens], weight)

    monkeypatch.setattr(distributed, "matmul_reduce_scatter", _fake_mmrs)
    out = layout.matmul_reduce_scatter(x, w_t)
    assert captured["shape"] == (8, 256)
    assert torch.count_nonzero(captured["pad_tail"]) == 0
    assert captured["world_size"] == 4
    assert captured["comm_mode"] == "aiv"
    assert captured["group_name"] == "tp"
    assert out.shape == (2, 512)


def test_token_parallel_layout_mmrs_rejects_small_graph_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_x = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        ndim=2,
        shape=(16, 2048),
        dtype=torch.bfloat16,
    )
    fake_w = SimpleNamespace(
        device=fake_x.device,
        ndim=2,
        shape=(2048, 6144),
        dtype=torch.bfloat16,
    )
    import xllm_kernel.ops.collectives as col

    monkeypatch.setattr(col, "has_matmul_reduce_scatter", lambda: True)

    small_layout = TokenParallelLayout(num_tokens=16, tp_size=4, tp_rank=0)
    large_layout = TokenParallelLayout(num_tokens=256, tp_size=4, tp_rank=0)
    fake_x_large = SimpleNamespace(
        device=fake_x.device,
        ndim=2,
        shape=(256, 2048),
        dtype=torch.bfloat16,
    )
    fake_x_k4096 = SimpleNamespace(
        device=fake_x.device,
        ndim=2,
        shape=(256, 4096),
        dtype=torch.bfloat16,
    )
    fake_w_k4096 = SimpleNamespace(
        device=fake_x.device,
        ndim=2,
        shape=(4096, 6144),
        dtype=torch.bfloat16,
    )

    eager_ctx = ForwardContext(
        attention_backend=None,
        device=torch.device("cpu"),
        metadata=SimpleNamespace(),
        layer_caches=[],
        execution_state=None,
    )
    graph_ctx = ForwardContext(
        attention_backend=None,
        device=torch.device("cpu"),
        metadata=SimpleNamespace(),
        layer_caches=[],
        execution_state=SimpleNamespace(),
    )

    with forward_context(eager_ctx):
        assert small_layout.can_matmul_reduce_scatter(fake_x, fake_w)
        assert large_layout.can_matmul_reduce_scatter(fake_x_large, fake_w)
        assert large_layout.can_matmul_reduce_scatter(fake_x_k4096, fake_w_k4096)
        assert not small_layout.can_matmul_reduce_scatter(fake_x, fake_w, comm_mode="ai_cpu")

    with forward_context(graph_ctx):
        assert not small_layout.can_matmul_reduce_scatter(fake_x, fake_w)
        assert large_layout.can_matmul_reduce_scatter(fake_x_large, fake_w)
        assert not large_layout.can_matmul_reduce_scatter(fake_x_k4096, fake_w_k4096)


def test_glm5_next_kda_uses_fused_mmrs_when_eligible(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python.models.glm5_next import Glm5NextKdaAttention

    layer = Glm5NextKdaAttention.__new__(Glm5NextKdaAttention)
    torch.nn.Module.__init__(layer)
    layer.cfg = SimpleNamespace(hidden_size=512)
    layer.tp = 4
    layer.num_heads_local = 2
    layer.head_dim = 128
    layer.conv_dim = 768
    layer.input_projection_sizes = (768, 2, 256)
    layer.layer_id = 0
    layer.conv_weight_t = torch.zeros(1)
    layer.forget_gate = None
    layer.activation = "silu"
    layer.in_proj_qkvbfg_a = lambda h: torch.zeros(1, h.shape[1], 768 + 2 + 256, dtype=h.dtype)
    layer._project_fg = lambda fg: (torch.zeros(1, fg.shape[1], 2, 128), torch.ones(1, fg.shape[1], 2, 128))
    layer.o_norm = lambda core, gate: core
    o_proj = torch.nn.Linear(256, 512, bias=False, dtype=torch.bfloat16)
    o_proj.use_w8a8 = False
    o_proj_spy = MagicMock(side_effect=AssertionError("separate o_proj should not run when MMRS is eligible"))
    o_proj.forward = o_proj_spy
    layer.o_proj = o_proj

    backend = SimpleNamespace(execute_linear=lambda *a, **kw: torch.ones(1, 4, 2, 128, dtype=torch.bfloat16))
    layout = TokenParallelLayout(num_tokens=4, tp_size=4, tp_rank=0)
    monkeypatch.setattr(TokenParallelLayout, "can_matmul_reduce_scatter", lambda self, flat, w_t: True)
    mmrs_mock = MagicMock(return_value=torch.full((1, 512), 3.0, dtype=torch.bfloat16))
    monkeypatch.setattr(TokenParallelLayout, "matmul_reduce_scatter", mmrs_mock)

    ctx = ForwardContext(
        attention_backend=backend, device=torch.device("cpu"), metadata=SimpleNamespace(), layer_caches=[]
    )
    with forward_context(ctx):
        out = layer(torch.zeros(1, 4, 512, dtype=torch.bfloat16), torch.arange(4), output_layout=layout)

    mmrs_mock.assert_called_once()
    o_proj_spy.assert_not_called()
    assert out.shape == (1, 1, 512)
    torch.testing.assert_close(out, torch.full((1, 1, 512), 3.0, dtype=torch.bfloat16))
