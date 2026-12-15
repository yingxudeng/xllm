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
"""Fused Ascend Triton head zero-padding and FP16 scaling for quantized MLA indexers."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "q_stride_t",
        "q_stride_h",
        "qs_stride_t",
        "w_stride_t",
        "weight_scale",
    ]
)
def _pad_indexer_inputs_kernel(
    q_in_ptr,
    qs_in_ptr,
    w_in_ptr,
    q_out_ptr,
    qs_out_ptr,
    w_out_ptr,
    num_tokens,
    q_stride_t,
    q_stride_h,
    qs_stride_t,
    w_stride_t,
    weight_scale,
    SRC_H: tl.constexpr,
    DST_H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    h_lanes = tl.arange(0, DST_H)
    h_valid = h_lanes < SRC_H
    d_lanes = tl.arange(0, HEAD_DIM)
    token = pid
    while token < num_tokens:
        t64 = token.to(tl.int64)
        qs_vals = tl.load(qs_in_ptr + t64 * qs_stride_t + h_lanes, mask=h_valid, other=0.0).to(tl.float16)
        tl.store(qs_out_ptr + t64 * DST_H + h_lanes, qs_vals)
        w_vals = tl.load(w_in_ptr + t64 * w_stride_t + h_lanes, mask=h_valid, other=0.0).to(tl.float32)
        tl.store(w_out_ptr + t64 * DST_H + h_lanes, (w_vals * weight_scale).to(tl.float16))
        q_block = tl.load(
            q_in_ptr + t64 * q_stride_t + h_lanes[:, None] * q_stride_h + d_lanes[None, :],
            mask=h_valid[:, None],
            other=0,
        )
        tl.store(
            q_out_ptr + t64 * (DST_H * HEAD_DIM) + h_lanes[:, None] * HEAD_DIM + d_lanes[None, :],
            q_block,
        )
        token += num_progs


def fused_pad_indexer_inputs(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    required_q_heads: int,
    weight_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Zero-pad INT8 Q, cast/pad FP16 q_scale, and scale/cast/pad FP16 weights in one launch.

    Returns None when inputs are outside the fused NPU Triton contract.
    """
    if (
        q.device.type != "npu"
        or q_scale.device != q.device
        or weights.device != q.device
        or q.ndim != 3
        or q_scale.ndim != 2
        or weights.ndim != 2
        or q.stride(-1) != 1
        or q_scale.stride(-1) != 1
        or weights.stride(-1) != 1
    ):
        return None
    num_tokens, src_heads, head_dim = q.shape
    if (
        required_q_heads <= src_heads
        or not _is_power_of_two(required_q_heads)
        or not _is_power_of_two(head_dim)
        or required_q_heads > 128
        or head_dim > 256
        or q_scale.shape != (num_tokens, src_heads)
        or weights.shape != (num_tokens, src_heads)
    ):
        return None
    q_out = torch.empty((num_tokens, required_q_heads, head_dim), dtype=q.dtype, device=q.device)
    qs_out = torch.empty((num_tokens, required_q_heads), dtype=torch.float16, device=q.device)
    w_out = torch.empty((num_tokens, required_q_heads), dtype=torch.float16, device=q.device)
    if num_tokens == 0:
        return q_out, qs_out, w_out
    _pad_indexer_inputs_kernel[(min(_NUM_VECTOR_CORES, num_tokens),)](
        q,
        q_scale,
        weights,
        q_out,
        qs_out,
        w_out,
        num_tokens,
        q.stride(0),
        q.stride(1),
        q_scale.stride(0),
        weights.stride(0),
        float(weight_scale),
        SRC_H=src_heads,
        DST_H=required_q_heads,
        HEAD_DIM=head_dim,
    )
    return q_out, qs_out, w_out
