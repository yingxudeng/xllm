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
"""Fused Ascend Triton kernel for GLM-5.3 KPool top-k tail scatter and masking."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_PERSISTENT_NUM_PROGRAMS = 48
_BLOCK_C = 1024


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "src_width",
        "src_stride_row",
        "out_stride_row",
        "mask_stride_row",
        "tc_stride",
    ]
)
def _kpool_finalize_indices_kernel(
    indices_ptr,
    token_count_ptr,
    attn_mask_ptr,
    out_ptr,
    batch_size,
    src_width,
    src_stride_row,
    out_stride_row,
    mask_stride_row,
    tc_stride,
    QUERY_WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    RATE: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    APPEND_TAIL: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    """Finalize KPool top-k indices in pure int32 vector ops, casting to int64 on store."""
    pid = tl.program_id(0)
    total_rows = batch_size * QUERY_WIDTH
    num_col_tiles: tl.constexpr = (OUT_WIDTH + BLOCK_C - 1) // BLOCK_C
    col_arange = tl.arange(0, BLOCK_C).to(tl.int32)
    tail_len: tl.constexpr = RATE - 1

    for row_idx in range(pid, total_rows, NUM_PROGRAMS):
        b = row_idx // QUERY_WIDTH
        q = row_idx - b * QUERY_WIDTH
        row64 = row_idx.to(tl.int64)
        active = tl.load(attn_mask_ptr + row64 * mask_stride_row).to(tl.int1)
        if APPEND_TAIL:
            tc = tl.load(token_count_ptr + b.to(tl.int64) * tc_stride).to(tl.int32)
            visible = tl.maximum(tc + (1 - QUERY_WIDTH + q), 0)
            tail_start = (visible // RATE) * RATE
            dest_start = tl.minimum(tail_start, TOPK)
        else:
            visible = 0
            tail_start = 0
            dest_start = OUT_WIDTH

        for c_tile in tl.static_range(num_col_tiles):
            cols = c_tile * BLOCK_C + col_arange
            out_valid = cols < OUT_WIDTH
            if not active:
                out_i32 = tl.full((BLOCK_C,), -1, tl.int32)
            elif APPEND_TAIL:
                in_src = (cols < TOPK) & (cols < src_width)
                vals = tl.load(indices_ptr + row64 * src_stride_row + cols, mask=in_src, other=-1).to(tl.int32)
                in_tail = (cols >= dest_start) & (cols < dest_start + tail_len)
                tail_pos = tail_start + (cols - dest_start)
                tail_val = tl.where(tail_pos < visible, tail_pos, -1)
                out_i32 = tl.where(in_tail, tail_val, vals)
            else:
                in_src = out_valid & (cols < src_width)
                out_i32 = tl.load(indices_ptr + row64 * src_stride_row + cols, mask=in_src, other=-1).to(tl.int32)
            tl.store(out_ptr + row64 * out_stride_row + cols, out_i32.to(tl.int64), mask=out_valid)


def finalize_kpool_fused_indices(
    indices: torch.Tensor,
    token_count: torch.Tensor,
    attention_mask: torch.Tensor,
    topk: int,
    rate: int,
    *,
    always_select_tail: bool,
) -> torch.Tensor | None:
    """Fuse GLM-5.3 KPool tail scatter, attention-mask fill, and int64 cast on NPU.

    Returns ``None`` if inputs fall outside the Triton fast-path domain so the
    caller can fall back to the standard PyTorch implementation.
    """
    if (
        indices.device.type not in ("npu", "privateuseone")
        or indices.ndim != 3
        or indices.dtype not in (torch.int32, torch.int64)
        or indices.stride(-1) != 1
        or attention_mask.device != indices.device
        or attention_mask.dtype != torch.bool
        or token_count.device != indices.device
        or token_count.dtype not in (torch.int32, torch.int64)
    ):
        return None

    batch_size, query_width, src_width = indices.shape
    if batch_size == 0 or query_width == 0:
        return None
    if tuple(attention_mask.shape) != (batch_size, query_width):
        return None
    if token_count.numel() != batch_size:
        return None

    append_tail = always_select_tail and query_width > 1
    if append_tail:
        if rate <= 1 or topk < 0:
            return None
        out_width = topk + rate - 1
    else:
        target_width = topk + (rate - 1 if always_select_tail else 0)
        out_width = min(src_width, target_width)
        if out_width <= 0:
            return None

    idx_2d = indices.reshape(batch_size * query_width, src_width)
    mask_1d = attention_mask.reshape(batch_size * query_width)
    tc_1d = token_count.reshape(batch_size)
    if not idx_2d.is_contiguous():
        idx_2d = idx_2d.contiguous()
    if not mask_1d.is_contiguous():
        mask_1d = mask_1d.contiguous()
    if not tc_1d.is_contiguous():
        tc_1d = tc_1d.contiguous()

    output = torch.empty((batch_size, query_width, out_width), dtype=torch.int64, device=indices.device)
    grid = (min(_PERSISTENT_NUM_PROGRAMS, batch_size * query_width),)
    _kpool_finalize_indices_kernel[grid](
        idx_2d,
        tc_1d,
        mask_1d,
        output.reshape(batch_size * query_width, out_width),
        batch_size,
        src_width,
        idx_2d.stride(0),
        out_width,
        mask_1d.stride(0),
        tc_1d.stride(0),
        QUERY_WIDTH=query_width,
        TOPK=topk,
        RATE=rate,
        OUT_WIDTH=out_width,
        APPEND_TAIL=append_tail,
        BLOCK_C=_BLOCK_C,
        NUM_PROGRAMS=_PERSISTENT_NUM_PROGRAMS,
    )
    return output


__all__ = ["finalize_kpool_fused_indices"]
