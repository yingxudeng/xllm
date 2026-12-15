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

"""Fused Ascend Triton MegaMoE owner input padding and routing dtype-cast kernel."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MAX_TOP_K = 64


@triton.jit
def _megamoe_pad_cast_kernel(
    h_in_ptr,
    w_in_ptr,
    id_in_ptr,
    h_out_ptr,
    w_out_ptr,
    id_out_ptr,
    token_count,
    token_capacity,
    h_cols_i32,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    c_offs = tl.arange(0, BLOCK_C)
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < K
    zeros_i32 = tl.zeros([BLOCK_C], dtype=tl.int32)
    zeros_f32 = tl.zeros([BLOCK_K], dtype=tl.float32)
    zeros_ki32 = tl.zeros([BLOCK_K], dtype=tl.int32)

    row = pid
    while row < token_capacity:
        row_i64 = row.to(tl.int64)
        h_dst = h_out_ptr + row_i64 * h_cols_i32
        if row < token_count:
            h_src = h_in_ptr + row_i64 * h_cols_i32
            col = 0
            while col < h_cols_i32:
                offs = col + c_offs
                mask = offs < h_cols_i32
                val = tl.load(h_src + offs, mask=mask, other=0)
                tl.store(h_dst + offs, val, mask=mask)
                col += BLOCK_C
            wv = tl.load(w_in_ptr + row_i64 * K + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            iv = tl.load(id_in_ptr + row_i64 * K + k_offs, mask=k_mask, other=0).to(tl.int32)
            tl.store(w_out_ptr + row_i64 * K + k_offs, wv, mask=k_mask)
            tl.store(id_out_ptr + row_i64 * K + k_offs, iv, mask=k_mask)
        else:
            col = 0
            while col < h_cols_i32:
                offs = col + c_offs
                mask = offs < h_cols_i32
                tl.store(h_dst + offs, zeros_i32, mask=mask)
                col += BLOCK_C
            tl.store(w_out_ptr + row_i64 * K + k_offs, zeros_f32, mask=k_mask)
            tl.store(id_out_ptr + row_i64 * K + k_offs, zeros_ki32, mask=k_mask)
        row += num_progs


def _is_capturing() -> bool:
    is_cap = getattr(torch.npu, "is_current_stream_capturing", None)
    return bool(is_cap is not None and is_cap())


def triton_megamoe_pad_owner_inputs(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    token_capacity: int,
    *,
    force_enable: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fuse MegaMoE hidden padding + topk_weights FP32 cast/pad + topk_ids INT32 cast/pad.

    Gated to padded ACLGraph capture (``token_count < token_capacity`` while
    capturing) where 5 separate kernels collapse into 1 launch (4.3x-7.2x speedup);
    returns ``None`` otherwise so eager and unpadded calls suffer zero regression.
    """
    device = hidden_states.device
    if device.type != "npu" or topk_weights.device != device or topk_ids.device != device:
        return None
    if not force_enable and not _is_capturing():
        return None
    if hidden_states.ndim != 2 or topk_weights.ndim != 2 or topk_ids.ndim != 2:
        return None
    token_count, hidden_dim = hidden_states.shape
    if (
        token_count <= 0
        or token_count >= token_capacity
        or topk_weights.shape[0] != token_count
        or topk_ids.shape[0] != token_count
        or topk_weights.shape[1] != topk_ids.shape[1]
    ):
        return None
    top_k = topk_weights.shape[1]
    if top_k <= 0 or top_k > _MAX_TOP_K:
        return None
    if (
        topk_weights.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or not (hidden_states.is_contiguous() and topk_weights.is_contiguous() and topk_ids.is_contiguous())
    ):
        return None
    row_bytes = hidden_dim * hidden_states.element_size()
    if row_bytes <= 0 or (row_bytes % 4) != 0:
        return None

    h_cols_i32 = row_bytes // 4
    block_k = triton.next_power_of_2(top_k)
    block_c = 4096 if h_cols_i32 >= 4096 else 2048

    owner_input = torch.empty((token_capacity, hidden_dim), dtype=hidden_states.dtype, device=device)
    padded_weights = torch.empty((token_capacity, top_k), dtype=torch.float32, device=device)
    padded_ids = torch.empty((token_capacity, top_k), dtype=torch.int32, device=device)

    grid = (min(_NUM_VECTOR_CORES, token_capacity),)
    _megamoe_pad_cast_kernel[grid](
        hidden_states.view(torch.int32),
        topk_weights,
        topk_ids,
        owner_input.view(torch.int32),
        padded_weights,
        padded_ids,
        token_count,
        token_capacity,
        h_cols_i32,
        K=top_k,
        BLOCK_K=block_k,
        BLOCK_C=block_c,
    )
    return owner_input, padded_weights, padded_ids
