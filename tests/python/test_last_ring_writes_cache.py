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

"""Unit tests for per-step caching and version invalidation in last_ring_writes."""

from __future__ import annotations

import pytest
import torch

from xllm.python.attention.dsa_metadata import last_ring_writes
from xllm.python.model_executor.forward_context import ForwardContext, forward_context


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401

        return torch.npu.is_available()
    except Exception:
        return False


def _devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if _has_npu():
        devs.append(torch.device("npu"))
    return devs


@pytest.mark.parametrize("device", _devices())
def test_last_ring_writes_caches_plan_across_layers_and_invalidates_on_mutation(device: torch.device) -> None:
    slots = torch.tensor([4, 1, 4, -1, 1, 2], dtype=torch.int64, device=device)
    values1 = torch.arange(12, dtype=torch.float32, device=device).reshape(6, 2)
    values2 = values1 + 100.0

    ctx = ForwardContext(None, device, None, [])
    with forward_context(ctx):
        s1, v1 = last_ring_writes(slots, values1, slot_capacity=8)
        s2, v2 = last_ring_writes(slots, values2, slot_capacity=8)
        assert s1 is s2
        assert torch.equal(s1.cpu(), torch.tensor([1, 2, 4], dtype=torch.int64))
        assert torch.equal(v1.cpu(), values1.cpu()[[4, 5, 2]])
        assert torch.equal(v2.cpu(), values2.cpu()[[4, 5, 2]])

        # In-place mutation increments slots._version and must invalidate the cached plan.
        slots[5] = -1
        s3, v3 = last_ring_writes(slots, values2, slot_capacity=8)
        assert s3 is not s1
        assert torch.equal(s3.cpu(), torch.tensor([1, 4], dtype=torch.int64))
        assert torch.equal(v3.cpu(), values2.cpu()[[4, 2]])

    # A fresh ForwardContext starts with an empty cache.
    ctx2 = ForwardContext(None, device, None, [])
    with forward_context(ctx2):
        s4, v4 = last_ring_writes(slots, values2, slot_capacity=8)
        assert s4 is not s3
        assert torch.equal(s4.cpu(), s3.cpu())
        assert torch.equal(v4.cpu(), v3.cpu())
