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

import pytest
import torch


@pytest.mark.parametrize(
    ("batch", "seq_len", "heads", "pools"),
    [(1, 1, 32, 64), (4, 8, 32, 128)],
)
def test_kpool_matmul_matches_einsum_cpu(batch: int, seq_len: int, heads: int, pools: int) -> None:
    torch.manual_seed(0)
    slab = torch.randn(batch, seq_len, heads, pools, dtype=torch.float32)
    weights = torch.randn(batch, seq_len, heads, dtype=torch.float32)
    ref = torch.einsum("bshp,bsh->bsp", slab, weights)
    got = torch.matmul(weights.unsqueeze(-2), slab).squeeze(-2)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="requires Ascend NPU")
def test_kpool_matmul_matches_einsum_npu() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(0)
    slab = torch.randn(4, 16, 32, 256, dtype=torch.float32, device=device)
    weights = torch.randn(4, 16, 32, dtype=torch.float32, device=device)
    ref = torch.einsum("bshp,bsh->bsp", slab, weights)
    got = torch.matmul(weights.unsqueeze(-2), slab).squeeze(-2)
    assert torch.equal(got, ref)
