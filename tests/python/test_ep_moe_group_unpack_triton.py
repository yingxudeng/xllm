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

"""Unit tests for single-launch NPU Triton EP MoE W8A8 group permute & unpack."""

from __future__ import annotations

import pytest
import torch

try:
    import torch_npu  # noqa: F401

    HAS_NPU = torch.npu.is_available()
except Exception:
    HAS_NPU = False

pytestmark = pytest.mark.skipif(not HAS_NPU, reason="Ascend NPU is required")


def _reference_group_unpack(
    received: torch.Tensor,
    received_counts: torch.Tensor,
    ep_size: int,
    local_experts: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    recv_rows = int(received.shape[0])
    expert_ids = torch.arange(local_experts, dtype=torch.float32, device=received.device).repeat(ep_size)
    recv_experts = torch.repeat_interleave(expert_ids, received_counts, output_size=recv_rows)
    order = torch.argsort(recv_experts, stable=True)
    received_i8 = received[:, :width].contiguous().index_select(0, order)
    received_scale = received[:, width:].contiguous().view(torch.float32).reshape(-1).index_select(0, order)
    group_list = received_counts.reshape(ep_size, local_experts).sum(0)
    return received_i8, received_scale, order, group_list


@pytest.mark.parametrize(
    ("ep_size", "local_experts", "width", "approx_rows", "all_zero"),
    [
        (4, 16, 2048, 32, False),
        (8, 16, 5120, 320, False),
        (8, 32, 7168, 1500, False),
        (16, 16, 7168, 4096, False),
        (32, 8, 7168, 6400, False),
        (1, 8, 256, 17, False),
        (4, 8, 512, 0, True),
        (8, 8, 128, 3, False),
    ],
)
def test_fused_ep_moe_group_unpack_matches_reference(
    ep_size: int,
    local_experts: int,
    width: int,
    approx_rows: int,
    all_zero: bool,
) -> None:
    from xllm.python.kernels_npu.triton.ep_moe_group_unpack import (
        can_use_fused_ep_moe_group_unpack,
        fused_ep_moe_group_unpack,
    )

    device = torch.device("npu:0")
    torch.manual_seed(42)
    g = ep_size * local_experts
    if all_zero:
        counts_cpu = torch.zeros((ep_size, local_experts), dtype=torch.int64)
    else:
        counts_cpu = torch.randint(0, max(2, 2 * approx_rows // g + 1), (ep_size, local_experts), dtype=torch.int64)
        counts_cpu[counts_cpu % 5 == 0] = 0
        if counts_cpu.sum() == 0:
            counts_cpu[0, 0] = 1
    recv_rows = int(counts_cpu.sum().item())
    received_counts = counts_cpu.reshape(-1).to(device)
    received = torch.randint(-128, 127, (recv_rows, width + 4), dtype=torch.int8, device=device)
    if recv_rows > 0:
        scales_f = torch.randn(recv_rows, dtype=torch.float32, device=device)
        received[:, width:] = scales_f.view(torch.int8).reshape(recv_rows, 4)

    assert can_use_fused_ep_moe_group_unpack(received, received_counts, ep_size, local_experts, width)
    ref_i8, ref_sc, ref_ord, ref_gl = _reference_group_unpack(received, received_counts, ep_size, local_experts, width)
    got_i8, got_sc, got_ord, got_gl = fused_ep_moe_group_unpack(
        received, received_counts, ep_size, local_experts, width
    )

    assert torch.equal(got_i8, ref_i8)
    assert torch.equal(got_sc, ref_sc)
    assert torch.equal(got_ord, ref_ord)
    assert torch.equal(got_gl, ref_gl)


def test_fused_ep_moe_group_unpack_npu_graph() -> None:
    from xllm.python.kernels_npu.triton.ep_moe_group_unpack import fused_ep_moe_group_unpack

    device = torch.device("npu:0")
    torch.manual_seed(7)
    ep_size, local_experts, width = 8, 16, 2048
    counts_cpu = torch.randint(1, 5, (ep_size, local_experts), dtype=torch.int64)
    recv_rows = int(counts_cpu.sum().item())
    received_counts = counts_cpu.reshape(-1).to(device)
    received = torch.randint(-128, 127, (recv_rows, width + 4), dtype=torch.int8, device=device)
    received[:, width:] = torch.randn(recv_rows, dtype=torch.float32, device=device).view(torch.int8).reshape(-1, 4)

    fused_ep_moe_group_unpack(received, received_counts, ep_size, local_experts, width)

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        got_i8, got_sc, got_ord, got_gl = fused_ep_moe_group_unpack(
            received, received_counts, ep_size, local_experts, width
        )

    # Permute counts with same total recv_rows and mutate payload before replay.
    perm_counts = counts_cpu.reshape(-1).flip(0).to(device)
    received_counts.copy_(perm_counts)
    received.copy_(torch.randint(-128, 127, received.shape, dtype=torch.int8, device=device))
    received[:, width:] = torch.randn(recv_rows, dtype=torch.float32, device=device).view(torch.int8).reshape(-1, 4)
    g.replay()
    torch.npu.synchronize()

    ref_i8, ref_sc, ref_ord, ref_gl = _reference_group_unpack(received, received_counts, ep_size, local_experts, width)
    assert torch.equal(got_i8, ref_i8)
    assert torch.equal(got_sc, ref_sc)
    assert torch.equal(got_ord, ref_ord)
    assert torch.equal(got_gl, ref_gl)
    del g
    torch.npu.empty_cache()
