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

"""Unit tests for DeepseekV41Attention grouped o_a_proj fused transpose BMM on NPU."""

from __future__ import annotations

import pytest
import torch

try:
    import torch_npu

    HAS_NPU = torch.npu.is_available()
except Exception:
    HAS_NPU = False

pytestmark = pytest.mark.skipif(not HAS_NPU, reason="Ascend NPU is required")


def _run_prepared_o_a_proj(
    out: torch.Tensor,
    wo_a_packed: torch.Tensor,
    n_local_groups: int,
    o_lora_rank: int,
) -> torch.Tensor:
    num_tokens = out.size(0)
    if num_tokens == 0:
        return out.new_empty((0, n_local_groups, o_lora_rank))
    if n_local_groups == 1 or num_tokens == 1:
        return torch.bmm(out.transpose(0, 1), wo_a_packed).transpose(0, 1)
    return torch_npu.npu_transpose_batchmatmul(
        out,
        wo_a_packed,
        perm_x1=[1, 0, 2],
        perm_x2=[0, 1, 2],
        perm_y=[1, 0, 2],
    )


@pytest.mark.parametrize(
    ("num_tokens", "n_local_groups", "group_dim", "o_lora_rank", "dtype"),
    [
        (0, 8, 512, 128, torch.bfloat16),
        (1, 1, 1024, 256, torch.bfloat16),
        (16, 1, 1024, 256, torch.bfloat16),
        (1, 8, 512, 128, torch.bfloat16),
        (2, 8, 512, 128, torch.bfloat16),
        (4, 16, 256, 64, torch.bfloat16),
        (64, 16, 512, 128, torch.bfloat16),
        (256, 32, 256, 64, torch.bfloat16),
        (16, 8, 256, 64, torch.float16),
    ],
)
def test_deepseek_v41_o_a_proj_matches_einsum(
    num_tokens: int,
    n_local_groups: int,
    group_dim: int,
    o_lora_rank: int,
    dtype: torch.dtype,
) -> None:
    device = torch.device("npu:0")
    torch.manual_seed(23)
    raw_weight = torch.randn(n_local_groups * o_lora_rank, group_dim, dtype=dtype, device=device)
    wo_a = raw_weight.view(n_local_groups, o_lora_rank, group_dim)
    wo_a_packed = wo_a.transpose(1, 2).contiguous()
    out = torch.randn(num_tokens, n_local_groups, group_dim, dtype=dtype, device=device)

    ref = torch.einsum("tgd,grd->tgr", out, wo_a)
    got = _run_prepared_o_a_proj(out, wo_a_packed, n_local_groups, o_lora_rank)

    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    if num_tokens > 0:
        assert torch.allclose(got, ref, atol=2e-2, rtol=1e-2)


def test_deepseek_v41_o_a_proj_npu_graph() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(9)
    num_tokens, n_local_groups, group_dim, o_lora_rank = 16, 16, 256, 64
    wo_a = torch.randn(n_local_groups, o_lora_rank, group_dim, dtype=torch.bfloat16, device=device)
    wo_a_packed = wo_a.transpose(1, 2).contiguous()
    out = torch.randn(num_tokens, n_local_groups, group_dim, dtype=torch.bfloat16, device=device)

    _run_prepared_o_a_proj(out, wo_a_packed, n_local_groups, o_lora_rank)

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        got = _run_prepared_o_a_proj(out, wo_a_packed, n_local_groups, o_lora_rank)

    out.copy_(torch.randn_like(out))
    g.replay()
    torch.npu.synchronize()

    ref = torch.einsum("tgd,grd->tgr", out, wo_a)
    assert torch.allclose(got, ref, atol=2e-2, rtol=1e-2)
    del g
    torch.npu.empty_cache()
