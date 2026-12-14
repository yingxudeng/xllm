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

"""Fused Ascend Triton index-translation kernels for SharedKVCacheLayout."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
# Keep indirect table gathers within the regime where multi-core Triton beats
# native GatherV2 in both Eager and ACLGraph without regression.
_MAX_INDIRECT_GATHER_ELEMS = 4096


def _in_npu_graph_capture() -> bool:
    npu = getattr(torch, "npu", None)
    if npu is None:
        return False
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    return bool(is_capturing is not None and is_capturing())


@triton.jit
def _strided_block_table_kernel(
    bt_ptr,
    out_ptr,
    num_elems,
    row_stride,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_blocks = tl.cdiv(num_elems, BLOCK_E)
    blk = pid
    while blk < num_blocks:
        offs = blk * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < num_elems
        bt = tl.load(bt_ptr + offs, mask=mask, other=-1)
        res = tl.where(bt >= 0, bt * row_stride, bt)
        tl.store(out_ptr + offs, res, mask=mask)
        blk += num_progs


@triton.jit
def _strided_slot_mapping_kernel(
    slot_ptr,
    out_ptr,
    num_elems,
    page_size,
    stride_tokens,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_blocks = tl.cdiv(num_elems, BLOCK_E)
    blk = pid
    while blk < num_blocks:
        offs = blk * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < num_elems
        slot = tl.load(slot_ptr + offs, mask=mask, other=-1)
        safe_slot = tl.maximum(slot, 0)
        row = safe_slot // page_size
        offset = safe_slot - row * page_size
        res = tl.where(slot >= 0, row * stride_tokens + offset, slot)
        tl.store(out_ptr + offs, res, mask=mask)
        blk += num_progs


@triton.jit
def _slab_slot_mapping_kernel(
    slot_ptr,
    rows_ptr,
    out_ptr,
    num_layers,
    num_elems,
    rows_stride,
    page_size,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = num_layers * num_elems
    num_blocks = tl.cdiv(total, BLOCK_E)
    blk = pid
    while blk < num_blocks:
        offs = blk * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < total
        elem_idx = offs % num_elems
        layer_idx = offs // num_elems
        slot = tl.load(slot_ptr + elem_idx, mask=mask, other=-1)
        safe_slot = tl.maximum(slot, 0)
        logical_row = safe_slot // page_size
        offset = safe_slot - logical_row * page_size
        phys_row = tl.load(rows_ptr + layer_idx * rows_stride + logical_row, mask=mask, other=0)
        translated = phys_row * page_size + offset
        tl.store(out_ptr + offs, tl.where(slot >= 0, translated, slot), mask=mask)
        blk += num_progs


@triton.jit
def _linear_state_indices_slab_kernel(
    idx_ptr,
    role_rows_ptr,
    ckpt_ptr,
    out_ptr,
    num_elems,
    has_ckpt: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_blocks = tl.cdiv(num_elems, BLOCK_E)
    blk = pid
    while blk < num_blocks:
        offs = blk * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < num_elems
        idx = tl.load(idx_ptr + offs, mask=mask, other=-1)
        safe_idx = tl.maximum(idx, 0)
        phys = tl.load(role_rows_ptr + safe_idx, mask=mask, other=0)
        if has_ckpt:
            phys = phys + tl.load(ckpt_ptr + offs, mask=mask, other=0)
        tl.store(out_ptr + offs, tl.where(idx >= 0, phys, idx), mask=mask)
        blk += num_progs


@triton.jit
def _linear_state_indices_mirrored_kernel(
    idx_ptr,
    slots_ptr,
    ckpt_ptr,
    out_ptr,
    num_elems,
    stride_or_num,
    denom,
    has_slots: tl.constexpr,
    use_ceil_div: tl.constexpr,
    has_ckpt: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_blocks = tl.cdiv(num_elems, BLOCK_E)
    blk = pid
    while blk < num_blocks:
        offs = blk * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < num_elems
        idx = tl.load(idx_ptr + offs, mask=mask, other=-1)
        if has_slots:
            safe_idx = tl.maximum(idx, 0)
            mapped = tl.load(slots_ptr + safe_idx, mask=mask, other=0)
            idx = tl.where(idx >= 0, mapped, idx)
        valid = idx >= 0
        if use_ceil_div:
            num_val = tl.maximum(idx, 0).to(tl.int64) * stride_or_num
            q = num_val // denom
            r = num_val - q * denom
            rows = (q + tl.where(r != 0, 1, 0)).to(idx.dtype)
        else:
            rows = idx * stride_or_num
        if has_ckpt:
            rows = rows + tl.load(ckpt_ptr + offs, mask=mask, other=0)
        tl.store(out_ptr + offs, tl.where(valid, rows, idx), mask=mask)
        blk += num_progs


def _is_supported_int_npu(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "npu" and tensor.dtype in (torch.int32, torch.int64) and tensor.is_contiguous()


def triton_full_block_table_strided(
    block_table: torch.Tensor,
    full_row_stride: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if not _is_supported_int_npu(block_table) or not _in_npu_graph_capture():
        return None
    num_elems = block_table.numel()
    if num_elems == 0:
        return None
    if out is not None:
        if (
            out.device != block_table.device
            or out.dtype != block_table.dtype
            or out.shape != block_table.shape
            or not out.is_contiguous()
        ):
            return None
        target = out
    else:
        target = torch.empty_like(block_table)
    block_e = 1024 if num_elems >= 2048 else 256
    grid = (min(_NUM_VECTOR_CORES, triton.cdiv(num_elems, block_e)),)
    _strided_block_table_kernel[grid](
        block_table,
        target,
        num_elems,
        full_row_stride,
        BLOCK_E=block_e,
    )
    return target


def triton_full_slot_mapping(
    slot_mapping: torch.Tensor,
    page_size_tokens: int,
    *,
    rows: torch.Tensor | None = None,
    full_row_stride: int = 1,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if not _is_supported_int_npu(slot_mapping) or page_size_tokens <= 0:
        return None
    num_elems = slot_mapping.numel()
    if num_elems == 0:
        return None
    if rows is not None:
        if (
            rows.device != slot_mapping.device
            or rows.dtype != slot_mapping.dtype
            or not rows.is_contiguous()
            or rows.ndim not in (1, 2)
        ):
            return None
        num_layers = rows.shape[0] if rows.ndim == 2 else 1
        total = num_layers * num_elems
        if total > _MAX_INDIRECT_GATHER_ELEMS:
            return None
        expected_shape = (*rows.shape[:-1], *slot_mapping.shape)
        if out is not None:
            if (
                out.device != slot_mapping.device
                or out.dtype != slot_mapping.dtype
                or out.shape != expected_shape
                or not out.is_contiguous()
            ):
                return None
            target = out
        else:
            target = torch.empty(expected_shape, dtype=slot_mapping.dtype, device=slot_mapping.device)
        block_e = 64
        grid = (min(_NUM_VECTOR_CORES, triton.cdiv(total, block_e)),)
        _slab_slot_mapping_kernel[grid](
            slot_mapping,
            rows,
            target,
            num_layers,
            num_elems,
            rows.shape[-1],
            page_size_tokens,
            BLOCK_E=block_e,
        )
        return target

    if out is not None:
        if (
            out.device != slot_mapping.device
            or out.dtype != slot_mapping.dtype
            or out.shape != slot_mapping.shape
            or not out.is_contiguous()
        ):
            return None
        target = out
    else:
        target = torch.empty_like(slot_mapping)
    block_e = 1024 if num_elems >= 2048 else 256
    grid = (min(_NUM_VECTOR_CORES, triton.cdiv(num_elems, block_e)),)
    _strided_slot_mapping_kernel[grid](
        slot_mapping,
        target,
        num_elems,
        page_size_tokens,
        full_row_stride * page_size_tokens,
        BLOCK_E=block_e,
    )
    return target


def triton_linear_state_indices_slab(
    state_indices: torch.Tensor,
    role_rows: torch.Tensor,
    *,
    checkpoint_offsets: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if (
        not _is_supported_int_npu(state_indices)
        or state_indices.ndim != 1
        or role_rows.device != state_indices.device
        or role_rows.dtype != state_indices.dtype
        or role_rows.ndim != 1
        or not role_rows.is_contiguous()
    ):
        return None
    num_elems = state_indices.numel()
    if num_elems == 0 or num_elems > _MAX_INDIRECT_GATHER_ELEMS:
        return None
    if checkpoint_offsets is not None:
        if (
            checkpoint_offsets.device != state_indices.device
            or checkpoint_offsets.dtype != state_indices.dtype
            or checkpoint_offsets.shape != state_indices.shape
            or not checkpoint_offsets.is_contiguous()
        ):
            return None
    out = torch.empty_like(state_indices)
    block_e = 64
    grid = (min(_NUM_VECTOR_CORES, triton.cdiv(num_elems, block_e)),)
    _linear_state_indices_slab_kernel[grid](
        state_indices,
        role_rows,
        checkpoint_offsets if checkpoint_offsets is not None else state_indices,
        out,
        num_elems,
        checkpoint_offsets is not None,
        BLOCK_E=block_e,
    )
    return out


def triton_linear_state_indices_mirrored(
    state_indices: torch.Tensor,
    *,
    slots: torch.Tensor | None = None,
    stride: int | None = None,
    numerator: int = 1,
    denominator: int = 1,
    checkpoint_offsets: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if not _is_supported_int_npu(state_indices) or state_indices.ndim != 1:
        return None
    use_ceil_div = stride is None
    if slots is None and not use_ceil_div and not _in_npu_graph_capture():
        return None
    num_elems = state_indices.numel()
    if num_elems == 0:
        return None
    if slots is not None:
        if (
            num_elems > _MAX_INDIRECT_GATHER_ELEMS
            or slots.device != state_indices.device
            or slots.dtype != state_indices.dtype
            or slots.ndim != 1
            or not slots.is_contiguous()
        ):
            return None
    if checkpoint_offsets is not None:
        if (
            checkpoint_offsets.device != state_indices.device
            or checkpoint_offsets.dtype != state_indices.dtype
            or checkpoint_offsets.shape != state_indices.shape
            or not checkpoint_offsets.is_contiguous()
        ):
            return None
    out = torch.empty_like(state_indices)
    block_e = 64 if slots is not None else (1024 if num_elems >= 2048 else 256)
    grid = (min(_NUM_VECTOR_CORES, triton.cdiv(num_elems, block_e)),)
    _linear_state_indices_mirrored_kernel[grid](
        state_indices,
        slots if slots is not None else state_indices,
        checkpoint_offsets if checkpoint_offsets is not None else state_indices,
        out,
        num_elems,
        numerator if use_ceil_div else stride,
        denominator if use_ceil_div else 1,
        slots is not None,
        use_ceil_div,
        checkpoint_offsets is not None,
        BLOCK_E=block_e,
    )
    return out
