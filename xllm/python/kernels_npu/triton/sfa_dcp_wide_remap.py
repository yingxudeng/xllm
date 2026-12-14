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
"""Fused Ascend Triton kernel for wide SFA-DCP sparse index remapping."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_PERSISTENT_PROGS = 48
_MAX_BLOCK_PREFIX = 2048
_MAX_TAIL_WIDTH = 64


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


@triton.jit
def _sfa_dcp_fill_wide_remap_kernel(
    packed_prefix_ptr,
    tail_slots_ptr,
    out_ptr,
    prefix_row_stride,
    tail_row_stride,
    out_row_stride,
    num_rows,
    index_topk,
    tail_width,
    dcp_rank,
    pbs_shift,
    dcp_shift,
    dcp_mask,
    block_mask,
    invalid_slot,
    BLOCK_PREFIX: tl.constexpr,
    BLOCK_TAIL: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    IS_INT64: tl.constexpr,
):
    pid = tl.program_id(0)
    tail_offs = tl.arange(0, BLOCK_TAIL)
    tail_in_bounds = tail_offs < tail_width
    out_dtype = tl.int64 if IS_INT64 else tl.int32
    inv_vec = tl.full([BLOCK_TAIL], invalid_slot, dtype=out_dtype)

    row = pid
    while row < num_rows:
        p_base = packed_prefix_ptr + row * prefix_row_stride
        o_base = out_ptr + row * out_row_stride

        owned_count = 0
        col = 0
        while col < index_topk:
            offs = col + tl.arange(0, BLOCK_PREFIX)
            mask = offs < index_topk
            vals = tl.load(p_base + offs, mask=mask, other=invalid_slot)
            tl.store(o_base + offs, vals, mask=mask)
            owned_count += tl.sum(tl.where(mask & (vals >= 0), 1, 0), axis=0)
            col += BLOCK_PREFIX

        tl.store(o_base + index_topk + tail_offs, inv_vec, mask=tail_in_bounds)

        t_base = tail_slots_ptr + row * tail_row_stride
        dst_idx = owned_count
        k = 0
        while k < tail_width:
            tv = tl.load(t_base + k)
            if tv >= 0:
                bid = tv >> pbs_shift
                if (bid & dcp_mask) == dcp_rank:
                    lslot = ((bid >> dcp_shift) << pbs_shift) | (tv & block_mask)
                    tl.store(o_base + dst_idx, lslot)
                    dst_idx += 1
            k += 1

        tail_end = owned_count + tail_width
        while dst_idx < tail_end:
            tl.store(o_base + dst_idx, invalid_slot)
            dst_idx += 1

        row += NUM_PROGS


def can_use_triton_fill_wide_remap(
    out: torch.Tensor,
    packed_prefix: torch.Tensor,
    tail_slots: torch.Tensor,
    *,
    physical_block_size: int,
    dcp_size: int,
) -> bool:
    if (
        out.device.type != "npu"
        or packed_prefix.device != out.device
        or tail_slots.device != out.device
        or out.dtype not in (torch.int32, torch.int64)
        or packed_prefix.dtype != out.dtype
        or tail_slots.dtype != out.dtype
        or out.ndim == 0
        or packed_prefix.shape[:-1] != out.shape[:-1]
        or tail_slots.shape[:-1] != out.shape[:-1]
    ):
        return False
    index_topk = int(packed_prefix.shape[-1])
    tail_width = int(tail_slots.shape[-1])
    if (
        index_topk <= 0
        or tail_width <= 0
        or tail_width > _MAX_TAIL_WIDTH
        or int(out.shape[-1]) != index_topk + tail_width
    ):
        return False
    if not (_is_power_of_two(physical_block_size) and _is_power_of_two(dcp_size)):
        return False
    return out.stride(-1) == 1 and packed_prefix.stride(-1) == 1 and tail_slots.stride(-1) == 1


def triton_fill_wide_remap(
    *,
    out: torch.Tensor,
    packed_prefix: torch.Tensor,
    tail_slots: torch.Tensor,
    physical_block_size: int,
    dcp_size: int,
    dcp_rank: int,
    invalid_slot: int,
) -> None:
    """Fuse wide SFA-DCP prefix copy, tail localization/compaction, and padding."""
    index_topk = int(packed_prefix.shape[-1])
    tail_width = int(tail_slots.shape[-1])
    total_width = int(out.shape[-1])
    num_rows = int(packed_prefix.numel() // index_topk)
    if num_rows == 0:
        return

    p2 = packed_prefix.reshape(num_rows, index_topk)
    t2 = tail_slots.reshape(num_rows, tail_width)
    o2 = out.reshape(num_rows, total_width)

    pbs_shift = physical_block_size.bit_length() - 1
    dcp_shift = dcp_size.bit_length() - 1
    block_prefix = min(_MAX_BLOCK_PREFIX, max(16, triton.next_power_of_2(index_topk)))
    block_tail = max(16, triton.next_power_of_2(tail_width))
    num_progs = min(num_rows, _MAX_PERSISTENT_PROGS)

    _sfa_dcp_fill_wide_remap_kernel[(num_progs,)](
        p2,
        t2,
        o2,
        p2.stride(0),
        t2.stride(0),
        o2.stride(0),
        num_rows,
        index_topk,
        tail_width,
        int(dcp_rank),
        pbs_shift,
        dcp_shift,
        dcp_size - 1,
        physical_block_size - 1,
        int(invalid_slot),
        BLOCK_PREFIX=block_prefix,
        BLOCK_TAIL=block_tail,
        NUM_PROGS=num_progs,
        IS_INT64=(out.dtype == torch.int64),
    )
