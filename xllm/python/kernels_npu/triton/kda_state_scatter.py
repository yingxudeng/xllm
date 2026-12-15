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

"""Fused Ascend Triton KDA conv + SSM cache state writeback kernel."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_BLOCK_C = 4096
_MIN_EAGER_BATCH = 4


@triton.jit
def _kda_state_scatter_f32_kernel(
    conv_cache_ptr,
    conv_src_ptr,
    conv_idx_ptr,
    ssm_cache_ptr,
    ssm_src_ptr,
    ssm_idx_ptr,
    batch_size,
    conv_cols_i32,
    ssm_cols_i32,
    ssm_chunks,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    c_offs = tl.arange(0, BLOCK_C)
    tasks_per_batch = 1 + ssm_chunks
    total_tasks = batch_size * tasks_per_batch

    task = pid
    while task < total_tasks:
        b = task // tasks_per_batch
        sub = task - b * tasks_per_batch
        b_i64 = b.to(tl.int64)
        if sub == 0:
            dst = tl.load(conv_idx_ptr + b_i64).to(tl.int64)
            s_base = conv_src_ptr + b_i64 * conv_cols_i32
            d_base = conv_cache_ptr + dst * conv_cols_i32
            col = 0
            while col < conv_cols_i32:
                offs = col + c_offs
                mask = offs < conv_cols_i32
                val = tl.load(s_base + offs, mask=mask, other=0)
                tl.store(d_base + offs, val, mask=mask)
                col += BLOCK_C
        else:
            chunk = sub - 1
            dst = tl.load(ssm_idx_ptr + b_i64).to(tl.int64)
            offs = chunk * BLOCK_C + c_offs
            mask = offs < ssm_cols_i32
            val = tl.load(ssm_src_ptr + b_i64 * ssm_cols_i32 + offs, mask=mask, other=0)
            tl.store(ssm_cache_ptr + dst * ssm_cols_i32 + offs, val, mask=mask)
        task += num_progs


@triton.jit
def _kda_state_scatter_cast_kernel(
    conv_cache_ptr,
    conv_src_ptr,
    conv_idx_ptr,
    ssm_cache_ptr,
    ssm_src_ptr,
    ssm_idx_ptr,
    batch_size,
    conv_cols_i32,
    ssm_cols,
    ssm_chunks,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    c_offs = tl.arange(0, BLOCK_C)
    tasks_per_batch = 1 + ssm_chunks
    total_tasks = batch_size * tasks_per_batch

    task = pid
    while task < total_tasks:
        b = task // tasks_per_batch
        sub = task - b * tasks_per_batch
        b_i64 = b.to(tl.int64)
        if sub == 0:
            dst = tl.load(conv_idx_ptr + b_i64).to(tl.int64)
            s_base = conv_src_ptr + b_i64 * conv_cols_i32
            d_base = conv_cache_ptr + dst * conv_cols_i32
            col = 0
            while col < conv_cols_i32:
                offs = col + c_offs
                mask = offs < conv_cols_i32
                val = tl.load(s_base + offs, mask=mask, other=0)
                tl.store(d_base + offs, val, mask=mask)
                col += BLOCK_C
        else:
            chunk = sub - 1
            dst = tl.load(ssm_idx_ptr + b_i64).to(tl.int64)
            offs = chunk * BLOCK_C + c_offs
            mask = offs < ssm_cols
            val = tl.load(ssm_src_ptr + b_i64 * ssm_cols + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(ssm_cache_ptr + dst * ssm_cols + offs, val, mask=mask)
        task += num_progs


def _is_capturing() -> bool:
    is_cap = getattr(torch.npu, "is_current_stream_capturing", None)
    return bool(is_cap is not None and is_cap())


def triton_kda_scatter_states(
    conv_cache: torch.Tensor,
    conv_write_idx: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_cache: torch.Tensor,
    ssm_write_idx: torch.Tensor,
    final_state: torch.Tensor,
) -> bool:
    """Fuse KDA conv_cache and ssm_cache state writebacks into 1 Triton kernel.

    Replaces ``conv_cache.index_copy_(0, conv_write_idx, conv_state)`` and
    ``ssm_cache.index_copy_(0, ssm_write_idx, final_state.float().contiguous())``
    with a single persistent VectorCore scatter (and inline float32 cast when
    ``final_state`` is BF16/FP16). Returns ``True`` if handled, else ``False``.
    """
    device = conv_cache.device
    if (
        device.type != "npu"
        or conv_write_idx.device != device
        or conv_state.device != device
        or ssm_cache.device != device
        or ssm_write_idx.device != device
        or final_state.device != device
    ):
        return False
    if (
        conv_write_idx.ndim != 1
        or ssm_write_idx.ndim != 1
        or conv_write_idx.dtype not in (torch.int32, torch.int64)
        or ssm_write_idx.dtype not in (torch.int32, torch.int64)
    ):
        return False
    batch_size = conv_write_idx.shape[0]
    if (
        batch_size <= 0
        or ssm_write_idx.shape[0] != batch_size
        or conv_state.shape[0] != batch_size
        or final_state.shape[0] != batch_size
        or conv_cache.shape[1:] != conv_state.shape[1:]
        or ssm_cache.shape[1:] != final_state.shape[1:]
        or conv_cache.dtype != conv_state.dtype
        or ssm_cache.dtype != torch.float32
        or final_state.dtype not in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return False
    if batch_size < _MIN_EAGER_BATCH and not _is_capturing():
        return False
    if not (
        conv_cache.is_contiguous()
        and conv_state.is_contiguous()
        and conv_write_idx.is_contiguous()
        and ssm_cache.is_contiguous()
        and final_state.is_contiguous()
        and ssm_write_idx.is_contiguous()
    ):
        return False

    conv_row_elems = conv_state.numel() // batch_size
    conv_row_bytes = conv_row_elems * conv_state.element_size()
    ssm_row_elems = final_state.numel() // batch_size
    if conv_row_bytes <= 0 or (conv_row_bytes % 4) != 0 or ssm_row_elems <= 0:
        return False

    conv_cols_i32 = conv_row_bytes // 4
    ssm_chunks = (ssm_row_elems + _BLOCK_C - 1) // _BLOCK_C
    grid = (min(_NUM_VECTOR_CORES, batch_size * (1 + ssm_chunks)),)

    conv_cache_i32 = conv_cache.reshape(conv_cache.shape[0], conv_row_elems).view(torch.int32)
    conv_state_i32 = conv_state.reshape(batch_size, conv_row_elems).view(torch.int32)

    if final_state.dtype == torch.float32:
        ssm_cache_i32 = ssm_cache.reshape(ssm_cache.shape[0], ssm_row_elems).view(torch.int32)
        ssm_state_i32 = final_state.reshape(batch_size, ssm_row_elems).view(torch.int32)
        _kda_state_scatter_f32_kernel[grid](
            conv_cache_i32,
            conv_state_i32,
            conv_write_idx,
            ssm_cache_i32,
            ssm_state_i32,
            ssm_write_idx,
            batch_size,
            conv_cols_i32,
            ssm_row_elems,
            ssm_chunks,
            BLOCK_C=_BLOCK_C,
        )
    else:
        _kda_state_scatter_cast_kernel[grid](
            conv_cache_i32,
            conv_state_i32,
            conv_write_idx,
            ssm_cache.reshape(ssm_cache.shape[0], ssm_row_elems),
            final_state.reshape(batch_size, ssm_row_elems),
            ssm_write_idx,
            batch_size,
            conv_cols_i32,
            ssm_row_elems,
            ssm_chunks,
            BLOCK_C=_BLOCK_C,
        )
    return True
