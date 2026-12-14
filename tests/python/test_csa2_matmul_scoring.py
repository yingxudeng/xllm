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

from __future__ import annotations

import pytest
import torch

from xllm.python.attention.csa2_attention import _indexer_score


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _ref_indexer_score(q: torch.Tensor, index_k: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    score = torch.einsum("shd,td->sht", q.float(), index_k.float())
    score = score.relu_() * weights.float().unsqueeze(-1)
    return score.sum(dim=1)


def test_indexer_score_matches_einsum_cpu() -> None:
    torch.manual_seed(0)
    q = torch.randn(7, 16, 64, dtype=torch.bfloat16)
    k = torch.randn(32, 64, dtype=torch.bfloat16)
    w = torch.randn(7, 16, dtype=torch.bfloat16)
    assert torch.allclose(_indexer_score(q, k, w), _ref_indexer_score(q, k, w), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_csa2_matmul_bit_exact_npu() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(42)
    q = torch.randn(16, 64, 128, dtype=torch.bfloat16, device=device)
    k = torch.randn(512, 128, dtype=torch.bfloat16, device=device)
    w = torch.randn(16, 64, dtype=torch.bfloat16, device=device)
    assert torch.allclose(_indexer_score(q, k, w), _ref_indexer_score(q, k, w), atol=1e-4, rtol=1e-4)

    probs = torch.softmax(torch.randn(16, 64, 512, dtype=torch.float32, device=device), dim=-1)
    kv_f = k.float()
    assert torch.allclose(torch.matmul(probs, kv_f), torch.einsum("shn,nd->shd", probs, kv_f), atol=1e-5, rtol=1e-5)
