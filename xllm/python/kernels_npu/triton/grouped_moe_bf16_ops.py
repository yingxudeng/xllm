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
"""Fused Ascend Triton pre-down and post-down ops for BF16 grouped MoE."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MAX_BLOCK = 2048
_EXPERT_BLOCK = 256


@triton.jit(do_not_specialize=["total_slots", "start_expert", "end_expert"])
def _pack_router_weights_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    expanded_row_idx_ptr,
    packed_weights_ptr,
    local_probs_ptr,
    sorted_idx_ptr,
    total_slots,
    start_expert,
    end_expert,
) -> None:
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    idx = pid
    while idx < total_slots:
        eid = tl.load(topk_ids_ptr + idx)
        ridx = tl.load(expanded_row_idx_ptr + idx)
        abs_idx = tl.where(ridx < 0, -ridx, ridx)
        tl.store(sorted_idx_ptr + idx, abs_idx)
        is_local = (eid >= start_expert) & (eid < end_expert)
        tl.store(local_probs_ptr + idx, tl.where(is_local, 1.0, 0.0))
        if is_local:
            weight = tl.load(topk_weights_ptr + idx).to(tl.float32)
            tl.store(packed_weights_ptr + abs_idx.to(tl.int64), weight)
        idx += num_progs


@triton.jit(do_not_specialize=["num_rows", "in_stride", "out_stride", "limit"])
def _clamped_swiglu_scale_kernel(
    gate_up_ptr,
    packed_weights_ptr,
    out_ptr,
    num_rows,
    in_stride,
    out_stride,
    limit,
    INTER: tl.constexpr,
    BLOCK_I: tl.constexpr,
    CLAMP: tl.constexpr,
    USE_WEIGHT: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    i_lanes = tl.arange(0, BLOCK_I)
    row = pid
    while row < num_rows:
        r64 = row.to(tl.int64)
        weight = 1.0
        if USE_WEIGHT:
            weight = tl.load(packed_weights_ptr + r64).to(tl.float32)
        in_base = r64 * in_stride
        out_base = r64 * out_stride
        for offset in range(0, INTER, BLOCK_I):
            col = offset + i_lanes
            valid = col < INTER
            gate = tl.load(gate_up_ptr + in_base + col, mask=valid, other=0.0).to(tl.float32)
            up = tl.load(gate_up_ptr + in_base + INTER + col, mask=valid, other=0.0).to(tl.float32)
            if CLAMP:
                gate = tl.minimum(gate, limit)
                up = tl.minimum(tl.maximum(up, -limit), limit)
            activated = (gate * tl.sigmoid(gate)) * up
            if USE_WEIGHT:
                activated = activated * weight
            tl.store(out_ptr + out_base + col, activated, mask=valid)
        row += num_progs


@triton.jit(do_not_specialize=["num_rows", "in_stride", "out_stride", "num_experts"])
def _masked_cast_f32_kernel(
    in_ptr,
    group_list_ptr,
    out_ptr,
    num_rows,
    in_stride,
    out_stride,
    num_experts,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    E_BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    e_lanes = tl.arange(0, E_BLOCK)
    total_valid = tl.zeros((), dtype=tl.int64)
    for e_offset in range(0, num_experts, E_BLOCK):
        e_idx = e_offset + e_lanes
        total_valid += tl.sum(tl.load(group_list_ptr + e_idx, mask=e_idx < num_experts, other=0).to(tl.int64), axis=0)
    h_lanes = tl.arange(0, BLOCK_H)
    row = pid
    while row < num_rows:
        r64 = row.to(tl.int64)
        in_base = r64 * in_stride
        out_base = r64 * out_stride
        if r64 < total_valid:
            for offset in range(0, HIDDEN, BLOCK_H):
                col = offset + h_lanes
                valid = col < HIDDEN
                val = tl.load(in_ptr + in_base + col, mask=valid, other=0.0).to(tl.float32)
                tl.store(out_ptr + out_base + col, val, mask=valid)
        else:
            zeros = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for offset in range(0, HIDDEN, BLOCK_H):
                col = offset + h_lanes
                tl.store(out_ptr + out_base + col, zeros, mask=col < HIDDEN)
        row += num_progs


def fused_grouped_moe_pre_down(
    gate_up: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    start_expert_id: int,
    end_expert_id: int,
    swiglu_limit: float,
    router_weight_before_down: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None:
    """Fuse FP32 clamped SwiGLU, packed router weighting, and output cast on NPU.

    Returns (activated, local_probs, sorted_indices) when the Triton path
    applies, or None to fall back to PyTorch ops.
    """
    if (
        gate_up.device.type != "npu"
        or gate_up.ndim != 2
        or gate_up.stride(-1) != 1
        or gate_up.shape[1] == 0
        or gate_up.shape[1] % 2 != 0
        or gate_up.dtype not in (torch.bfloat16, torch.float16)
    ):
        return None
    num_rows, two_inter = gate_up.shape
    inter = two_inter // 2
    clamp_swiglu = 0.0 < swiglu_limit < 1_000_000.0
    if not router_weight_before_down:
        from xllm.python.model_executor.forward_context import in_acl_graph

        if not in_acl_graph():
            return None
    activated = torch.empty((num_rows, inter), dtype=gate_up.dtype, device=gate_up.device)
    if num_rows == 0:
        if router_weight_before_down:
            return (
                activated,
                torch.empty(topk_ids.shape, dtype=torch.float32, device=gate_up.device),
                torch.empty_like(expanded_row_idx),
            )
        return activated, None, None
    local_probs: torch.Tensor | None = None
    sorted_indices: torch.Tensor | None = None
    packed_weights: torch.Tensor = gate_up
    if router_weight_before_down:
        flat_ids = topk_ids.reshape(-1).contiguous()
        flat_weights = topk_weights.reshape(-1).contiguous()
        flat_row_idx = expanded_row_idx.reshape(-1).contiguous()
        if flat_ids.numel() != num_rows or flat_weights.numel() != num_rows or flat_row_idx.numel() != num_rows:
            return None
        packed_weights = torch.zeros(num_rows, dtype=torch.float32, device=gate_up.device)
        local_probs = torch.empty(topk_ids.shape, dtype=torch.float32, device=gate_up.device)
        sorted_indices = torch.empty_like(expanded_row_idx)
        _pack_router_weights_kernel[(min(_NUM_VECTOR_CORES, num_rows),)](
            flat_ids,
            flat_weights,
            flat_row_idx,
            packed_weights,
            local_probs.reshape(-1),
            sorted_indices.reshape(-1),
            num_rows,
            start_expert_id,
            end_expert_id,
        )
    block_i = min(_MAX_BLOCK, triton.next_power_of_2(inter))
    _clamped_swiglu_scale_kernel[(min(_NUM_VECTOR_CORES, num_rows),)](
        gate_up,
        packed_weights,
        activated,
        num_rows,
        gate_up.stride(0),
        activated.stride(0),
        float(swiglu_limit),
        INTER=inter,
        BLOCK_I=block_i,
        CLAMP=clamp_swiglu,
        USE_WEIGHT=router_weight_before_down,
    )
    return activated, local_probs, sorted_indices


def fused_grouped_moe_post_down_mask_cast(
    expert_output: torch.Tensor,
    group_list: torch.Tensor,
) -> torch.Tensor | None:
    """Zero uninitialized grouped-GEMM tail rows and cast to FP32 in one launch."""
    if (
        expert_output.device.type != "npu"
        or group_list.device != expert_output.device
        or expert_output.ndim != 2
        or expert_output.stride(-1) != 1
        or group_list.ndim != 1
        or not group_list.is_contiguous()
    ):
        return None
    num_rows, hidden = expert_output.shape
    out = torch.empty((num_rows, hidden), dtype=torch.float32, device=expert_output.device)
    if num_rows == 0 or hidden == 0:
        return out
    block_h = min(_MAX_BLOCK, triton.next_power_of_2(hidden))
    _masked_cast_f32_kernel[(min(_NUM_VECTOR_CORES, num_rows),)](
        expert_output,
        group_list,
        out,
        num_rows,
        expert_output.stride(0),
        out.stride(0),
        group_list.numel(),
        HIDDEN=hidden,
        BLOCK_H=block_h,
        E_BLOCK=_EXPERT_BLOCK,
    )
    return out
