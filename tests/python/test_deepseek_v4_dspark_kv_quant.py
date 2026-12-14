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

from xllm.python import kernels
from xllm.python.models.deepseek_v4_dspark import DeepseekV4DSparkModel


def test_write_context_kv_shares_single_dynamic_quant_across_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    model = DeepseekV4DSparkModel.__new__(DeepseekV4DSparkModel)
    torch.nn.Module.__init__(model)

    projected = torch.randn(4, 16, dtype=torch.bfloat16)

    class _FakeNpuTensor:
        def __init__(self, data: torch.Tensor) -> None:
            self._data = data
            self.device = SimpleNamespace(type="npu")

        def __getattr__(self, name: str):
            return getattr(self._data, name)

    fake_proj = _FakeNpuTensor(projected)
    model.main_proj = SimpleNamespace(in_features=32, __call__=lambda _self, x: x)
    model.main_proj = MagicMock(return_value=fake_proj)
    model.main_proj.in_features = 32
    model.main_norm = MagicMock(return_value=fake_proj)
    model.rotary = SimpleNamespace(cos_sin_cache=torch.ones(16, 8, dtype=torch.bfloat16))

    layers = []
    for _ in range(3):
        kv_proj = MagicMock()
        kv_proj.forward_quantized = MagicMock(return_value=torch.ones(4, 8, dtype=torch.bfloat16))
        attn = SimpleNamespace(
            kv_proj=kv_proj,
            kv_a_layernorm=lambda t: t,
            head_dim=8,
            nope_head_dim=4,
            rope_head_dim=4,
            project_kv=MagicMock(),
        )
        layers.append(SimpleNamespace(self_attn=attn))
    model.layers = layers  # type: ignore[assignment]

    dq_mock = MagicMock(return_value=(torch.zeros(4, 16, dtype=torch.int8), torch.ones(4, dtype=torch.float32)))
    rope_mock = MagicMock()
    scatter_mock = MagicMock()
    monkeypatch.setattr(kernels, "dynamic_quant", dq_mock, raising=False)
    monkeypatch.setattr(kernels, "npu_inplace_partial_rotary_mul", rope_mock, raising=False)
    monkeypatch.setattr("xllm.python.models.deepseek_v4_dspark.scatter_by_slot", scatter_mock)

    caches = [SimpleNamespace(swa=torch.zeros(8, 1, 8, dtype=torch.bfloat16)) for _ in range(3)]
    target_hidden = torch.randn(4, 32, dtype=torch.bfloat16)
    positions = torch.arange(4, dtype=torch.int32)
    cache_slots = MagicMock()
    cache_slots.numel.return_value = 4
    cache_slots.reshape.return_value = cache_slots
    cache_slots.to.return_value = torch.arange(4, dtype=torch.long)

    out = model.write_context_kv(target_hidden, positions, cache_slots, caches, None)
    assert out is fake_proj
    dq_mock.assert_called_once_with(fake_proj)
    assert rope_mock.call_count == 3
    assert scatter_mock.call_count == 3
    for layer in layers:
        layer.self_attn.kv_proj.forward_quantized.assert_called_once()
        layer.self_attn.project_kv.assert_not_called()
