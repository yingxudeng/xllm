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

from xllm.python.models.deepseek_v4 import DeepseekV4Indexer
from xllm.python.models.deepseek_v32 import DeepseekV3Indexer, create_hadamard_matrix


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _make_v3_indexer(device: torch.device, head_dim: int = 128) -> DeepseekV3Indexer:
    idx = object.__new__(DeepseekV3Indexer)
    torch.nn.Module.__init__(idx)
    idx.head_dim = head_dim
    idx.register_buffer("hadamard", create_hadamard_matrix(head_dim, torch.bfloat16, device), persistent=False)
    idx._scaled_hadamard_cache = None
    return idx


def _make_v4_indexer(device: torch.device, head_dim: int = 128) -> DeepseekV4Indexer:
    idx = object.__new__(DeepseekV4Indexer)
    torch.nn.Module.__init__(idx)
    idx.head_dim = head_dim
    idx.hadamard_scale = head_dim**-0.5
    padded = 1 << (head_dim - 1).bit_length()
    idx.register_buffer("hadamard", create_hadamard_matrix(padded, torch.bfloat16, device), persistent=False)
    idx._scaled_hadamard_cache = None
    return idx


def test_prescaled_hadamard_cache_invalidation_cpu() -> None:
    device = torch.device("cpu")
    idx3 = _make_v3_indexer(device, head_dim=16)
    first = idx3._get_scaled_hadamard()
    assert idx3._get_scaled_hadamard() is first
    with torch.no_grad():
        idx3.hadamard.mul_(2.0)
    second = idx3._get_scaled_hadamard()
    assert second is not first
    assert torch.allclose(second.float(), idx3.hadamard.float() * (16**-0.5), atol=1e-2)

    idx3.hadamard = torch.eye(16, dtype=torch.bfloat16)
    third = idx3._get_scaled_hadamard()
    assert third is not second
    assert torch.allclose(third.float(), torch.eye(16) * (16**-0.5), atol=1e-2)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_npu_prescaled_hadamard_parity() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(0)

    idx3 = _make_v3_indexer(device, head_dim=128)
    q = torch.randn(32, 64, 128, dtype=torch.bfloat16, device=device)
    ref_v3 = torch.matmul(q, idx3.hadamard) * (128**-0.5)
    opt_v3 = torch.matmul(q, idx3._get_scaled_hadamard())
    cos_v3 = torch.nn.functional.cosine_similarity(ref_v3.float().flatten(), opt_v3.float().flatten(), dim=0).item()
    assert cos_v3 >= 0.99998

    idx4 = _make_v4_indexer(device, head_dim=128)
    ref_v4 = torch.nn.functional.linear(q.reshape(-1, 128), idx4.hadamard).reshape(q.shape) * idx4.hadamard_scale
    opt_v4 = idx4._rotate_hadamard(q)
    cos_v4 = torch.nn.functional.cosine_similarity(ref_v4.float().flatten(), opt_v4.float().flatten(), dim=0).item()
    assert cos_v4 >= 0.99998

    # Mutating hadamard in place invalidates cache on NPU too.
    with torch.no_grad():
        idx4.hadamard.mul_(-1.0)
    opt_v4_neg = idx4._rotate_hadamard(q)
    assert torch.equal(opt_v4_neg, -opt_v4)
