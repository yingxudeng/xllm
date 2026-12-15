# Copyright 2026 The xLLM Authors. All Rights Reserved.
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
# ==============================================================================
"""Tests for fused Ascend Triton pre-down and post-down BF16 grouped MoE ops."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.kernels_npu.triton.grouped_moe_bf16_ops import (
    fused_grouped_moe_post_down_mask_cast,
    fused_grouped_moe_pre_down,
)


def _npu_device() -> torch.device:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("NPU unavailable")
    return torch.device(f"npu:{torch_npu.npu.current_device()}")


def _ref_pre_down(
    gate_up: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    start_expert: int,
    end_expert: int,
    swiglu_limit: float,
    router_weight_before_down: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    clamp_swiglu = 0.0 < swiglu_limit < 1_000_000.0
    gate, up = gate_up.float().chunk(2, dim=-1)
    if clamp_swiglu:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    activated = F.silu(gate) * up
    if router_weight_before_down:
        local_mask = (topk_ids >= start_expert) & (topk_ids < end_expert)
        packed_w = torch.zeros_like(topk_weights.reshape(-1))
        packed_w.scatter_add_(0, expanded_row_idx.abs().long(), (topk_weights * local_mask).reshape(-1))
        activated = activated * packed_w.unsqueeze(-1)
        return activated.to(gate_up.dtype), local_mask.float(), expanded_row_idx.abs()
    return activated.to(gate_up.dtype), None, None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("clamp", [7.0, 0.0])
@pytest.mark.parametrize("num_tokens,start_e,end_e", [(1, 0, 32), (16, 32, 64), (64, 0, 256)])
def test_fused_grouped_moe_pre_down_router_weight_exact(
    dtype: torch.dtype, clamp: float, num_tokens: int, start_e: int, end_e: int
) -> None:
    import torch_npu

    device = _npu_device()
    torch.manual_seed(7)
    num_experts, topk, inter = 256, 8, 2048
    n_rows = num_tokens * topk
    gate_up = torch.randn((n_rows, 2 * inter), dtype=dtype, device=device)
    topk_ids = torch.randint(0, num_experts, (num_tokens, topk), dtype=torch.int32, device=device)
    topk_w = F.softmax(torch.randn((num_tokens, topk), dtype=torch.float32, device=device), dim=-1)
    dummy_h = torch.empty((num_tokens, 16), dtype=dtype, device=device)
    _, ridx, _, _ = torch_npu.npu_moe_init_routing_v2(
        dummy_h,
        topk_ids,
        scale=None,
        active_num=n_rows,
        expert_num=num_experts,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=[start_e, end_e],
        quant_mode=-1,
    )
    got = fused_grouped_moe_pre_down(gate_up, topk_ids, topk_w, ridx, start_e, end_e, clamp, True)
    assert got is not None
    ref = _ref_pre_down(gate_up, topk_ids, topk_w, ridx, start_e, end_e, clamp, True)
    tol = 1e-2 if dtype == torch.bfloat16 else 2e-3
    assert torch.allclose(got[0].float(), ref[0].float(), atol=tol, rtol=tol)
    assert got[1] is not None and ref[1] is not None and torch.equal(got[1], ref[1])
    assert got[2] is not None and ref[2] is not None and torch.equal(got[2], ref[2])


def test_fused_grouped_moe_post_down_mask_cast_clears_nan_tail() -> None:
    device = _npu_device()
    torch.manual_seed(17)
    num_rows, hidden = 128, 7168
    eo = torch.randn((num_rows, hidden), dtype=torch.bfloat16, device=device)
    # Poison uninitialized tail rows with NaN/Inf to ensure masking prevents NaN propagation.
    eo[73:] = float("nan")
    gl = torch.zeros(32, dtype=torch.int64, device=device)
    gl[0] = 40
    gl[5] = 33
    got = fused_grouped_moe_post_down_mask_cast(eo, gl)
    assert got is not None
    assert got.dtype == torch.float32
    assert not torch.isnan(got).any()
    assert torch.equal(got[:73], eo[:73].float())
    assert torch.equal(got[73:], torch.zeros((num_rows - 73, hidden), dtype=torch.float32, device=device))


def test_fused_grouped_moe_pre_and_post_npu_graph_capture() -> None:
    import torch_npu

    device = _npu_device()
    torch.manual_seed(29)
    num_tokens, topk, inter, hidden, num_experts = 16, 8, 2048, 4096, 64
    n_rows = num_tokens * topk
    gate_up = torch.randn((n_rows, 2 * inter), dtype=torch.bfloat16, device=device)
    eo = torch.randn((n_rows, hidden), dtype=torch.bfloat16, device=device)
    topk_ids = torch.randint(0, num_experts, (num_tokens, topk), dtype=torch.int32, device=device)
    topk_w = F.softmax(torch.randn((num_tokens, topk), dtype=torch.float32, device=device), dim=-1)
    dummy_h = torch.empty((num_tokens, 16), dtype=torch.bfloat16, device=device)
    _, ridx, gl, _ = torch_npu.npu_moe_init_routing_v2(
        dummy_h,
        topk_ids,
        scale=None,
        active_num=n_rows,
        expert_num=num_experts,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=[0, 32],
        quant_mode=-1,
    )
    gl = gl[:32]

    # Warmup compile before capture.
    _ = fused_grouped_moe_pre_down(gate_up, topk_ids, topk_w, ridx, 0, 32, 7.0, True)
    _ = fused_grouped_moe_post_down_mask_cast(eo, gl)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        pre_g = fused_grouped_moe_pre_down(gate_up, topk_ids, topk_w, ridx, 0, 32, 7.0, True)
        post_g = fused_grouped_moe_post_down_mask_cast(eo, gl)
    assert pre_g is not None and post_g is not None
    gate_up.copy_(torch.randn_like(gate_up))
    eo.copy_(torch.randn_like(eo))
    graph.replay()
    torch.npu.synchronize()

    ref_pre = _ref_pre_down(gate_up, topk_ids, topk_w, ridx, 0, 32, 7.0, True)
    assert torch.allclose(pre_g[0].float(), ref_pre[0].float(), atol=1e-2, rtol=1e-2)
    valid = torch.arange(n_rows, device=device) < gl.sum()
    ref_post = torch.where(valid.unsqueeze(-1), eo, 0).float()
    assert torch.equal(post_g, ref_post)
    del graph
    torch.npu.empty_cache()
