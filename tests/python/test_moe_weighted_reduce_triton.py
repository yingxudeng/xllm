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

"""Unit tests for fused NPU Triton FP32-accumulated weighted expert reduction."""

from __future__ import annotations

import pytest
import torch

try:
    import torch_npu  # noqa: F401

    HAS_NPU = torch.npu.is_available()
except Exception:
    HAS_NPU = False

pytestmark = pytest.mark.skipif(not HAS_NPU, reason="Ascend NPU is required")


def _reference_weighted_sum(
    current: torch.Tensor,
    flat_weights: torch.Tensor,
    n_tokens: int,
    topk: int,
    hidden: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    weighted = (current * flat_weights.unsqueeze(-1)).float()
    return weighted.view(n_tokens, topk, hidden).sum(1).to(out_dtype)


@pytest.mark.parametrize(
    ("n_tokens", "topk", "hidden", "dtype"),
    [
        (0, 8, 5120, torch.bfloat16),
        (1, 8, 5120, torch.bfloat16),
        (4, 8, 5120, torch.bfloat16),
        (16, 8, 5120, torch.bfloat16),
        (64, 8, 6144, torch.bfloat16),
        (256, 8, 5120, torch.bfloat16),
        (17, 6, 1537, torch.float16),
        (8, 4, 2048, torch.float32),
    ],
)
def test_fused_weighted_expert_sum_matches_reference(
    n_tokens: int,
    topk: int,
    hidden: int,
    dtype: torch.dtype,
) -> None:
    from xllm.python.kernels_npu.triton.moe_weighted_reduce import (
        can_use_fused_weighted_expert_sum,
        fused_weighted_expert_sum,
    )

    device = torch.device("npu:0")
    torch.manual_seed(13)
    current = torch.randn((n_tokens * topk, hidden), dtype=dtype, device=device)
    flat_weights = torch.randn((n_tokens * topk,), dtype=torch.float32, device=device)

    assert can_use_fused_weighted_expert_sum(current, flat_weights, n_tokens, topk, hidden, graph_mode=True)
    ref = _reference_weighted_sum(current, flat_weights, n_tokens, topk, hidden, dtype)
    got = fused_weighted_expert_sum(current, flat_weights, n_tokens, topk, hidden, dtype)

    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    if n_tokens > 0:
        if dtype == torch.bfloat16:
            assert torch.equal(got, ref)
        else:
            assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_fused_weighted_expert_sum_npu_graph() -> None:
    from xllm.python.kernels_npu.triton.moe_weighted_reduce import fused_weighted_expert_sum

    device = torch.device("npu:0")
    torch.manual_seed(19)
    n_tokens, topk, hidden = 16, 8, 5120
    current = torch.randn((n_tokens * topk, hidden), dtype=torch.bfloat16, device=device)
    flat_weights = torch.randn((n_tokens * topk,), dtype=torch.float32, device=device)

    fused_weighted_expert_sum(current, flat_weights, n_tokens, topk, hidden, torch.bfloat16)

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        got = fused_weighted_expert_sum(current, flat_weights, n_tokens, topk, hidden, torch.bfloat16)

    current.copy_(torch.randn_like(current))
    flat_weights.copy_(torch.randn_like(flat_weights))
    g.replay()
    torch.npu.synchronize()

    ref = _reference_weighted_sum(current, flat_weights, n_tokens, topk, hidden, torch.bfloat16)
    assert torch.equal(got, ref)
    del g
    torch.npu.empty_cache()
