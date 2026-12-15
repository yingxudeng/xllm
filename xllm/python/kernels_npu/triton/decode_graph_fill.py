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

"""Fused Ascend Triton kernels for DecodeAclGraphRunner per-step static input filling."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_INT_DTYPES = (torch.int32, torch.int64)


@triton.jit
def _fill_decode_entry_all_kernel(
    dst_ids_ptr,
    src_ids_ptr,
    dst_pos_ptr,
    src_pos_ptr,
    dst_slots_ptr,
    src_slots_ptr,
    dst_lens_ptr,
    src_lens_ptr,
    dst_table_ptr,
    src_table_ptr,
    batch_size,
    padded_batch,
    seq_count,
    padded_seqs,
    pages,
    src_cols,
    dst_cols,
    page_size,
    max_query_len,
    mask_by_kv: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Program 0 fills all 1D metadata vectors (input_ids, positions, slot_mapping, kv_seq_lens_delta).
    if pid == 0:
        b_offs = tl.arange(0, BLOCK_B)
        pos = 0
        while pos < padded_batch:
            offs = pos + b_offs
            m_pad = offs < padded_batch
            m_real = offs < batch_size
            ids_v = tl.load(src_ids_ptr + offs, mask=m_real, other=0).to(dst_ids_ptr.dtype.element_ty)
            pos_v = tl.load(src_pos_ptr + offs, mask=m_real, other=0).to(dst_pos_ptr.dtype.element_ty)
            slot_v = tl.load(src_slots_ptr + offs, mask=m_real, other=-1).to(dst_slots_ptr.dtype.element_ty)
            tl.store(dst_ids_ptr + offs, ids_v, mask=m_pad)
            tl.store(dst_pos_ptr + offs, pos_v, mask=m_pad)
            tl.store(dst_slots_ptr + offs, slot_v, mask=m_pad)
            pos += BLOCK_B

        pos = 0
        while pos < padded_seqs:
            offs = pos + b_offs
            m_pad = offs < padded_seqs
            m_real = offs < seq_count
            len_v = tl.load(src_lens_ptr + offs, mask=m_real, other=max_query_len).to(dst_lens_ptr.dtype.element_ty)
            tl.store(dst_lens_ptr + offs, len_v, mask=m_pad)
            pos += BLOCK_B

    # All programs stripe block_table rows [0..padded_seqs), fusing copy + kv_len mask + zero fill.
    c_offs = tl.arange(0, BLOCK_C)
    zeros = tl.zeros([BLOCK_C], dtype=dst_table_ptr.dtype.element_ty)
    r = pid
    while r < padded_seqs:
        r_i64 = r.to(tl.int64)
        dst_base = dst_table_ptr + r_i64 * dst_cols
        if r < seq_count:
            src_base = src_table_ptr + r_i64 * src_cols
            kv_len = tl.load(src_lens_ptr + r_i64).to(tl.int64) if mask_by_kv else 0
            col = 0
            while col < dst_cols:
                offs = col + c_offs
                m_dst = offs < dst_cols
                m_src = offs < pages
                if mask_by_kv:
                    m_valid = m_src & ((offs.to(tl.int64) * page_size) < kv_len)
                else:
                    m_valid = m_src
                val = tl.load(src_base + offs, mask=m_valid, other=0).to(dst_table_ptr.dtype.element_ty)
                tl.store(dst_base + offs, val, mask=m_dst)
                col += BLOCK_C
        else:
            col = 0
            while col < dst_cols:
                offs = col + c_offs
                m_dst = offs < dst_cols
                tl.store(dst_base + offs, zeros, mask=m_dst)
                col += BLOCK_C
        r += num_progs


@triton.jit
def _fill_table_and_slots_kernel(
    dst_table_ptr,
    src_table_ptr,
    dst_slots_ptr,
    src_slots_ptr,
    num_reqs,
    padded_reqs,
    copy_cols,
    src_cols,
    dst_cols,
    batch_size,
    padded_batch,
    pad_page,
    BLOCK_C: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    c_offs = tl.arange(0, BLOCK_C)
    pad_vec = tl.full([BLOCK_C], pad_page, dtype=dst_table_ptr.dtype.element_ty)

    if pid == 0:
        s_offs = tl.arange(0, BLOCK_S)
        pos = 0
        while pos < padded_batch:
            offs = pos + s_offs
            m_pad = offs < padded_batch
            m_real = offs < batch_size
            val = tl.load(src_slots_ptr + offs, mask=m_real, other=-1).to(dst_slots_ptr.dtype.element_ty)
            tl.store(dst_slots_ptr + offs, val, mask=m_pad)
            pos += BLOCK_S

    r = pid
    while r < padded_reqs:
        r_i64 = r.to(tl.int64)
        dst_base = dst_table_ptr + r_i64 * dst_cols
        if r < num_reqs:
            src_base = src_table_ptr + r_i64 * src_cols
            col = 0
            while col < dst_cols:
                offs = col + c_offs
                m_dst = offs < dst_cols
                m_src = offs < copy_cols
                val = tl.load(src_base + offs, mask=m_src, other=pad_page).to(dst_table_ptr.dtype.element_ty)
                tl.store(dst_base + offs, val, mask=m_dst)
                col += BLOCK_C
        else:
            col = 0
            while col < dst_cols:
                offs = col + c_offs
                m_dst = offs < dst_cols
                tl.store(dst_base + offs, pad_vec, mask=m_dst)
                col += BLOCK_C
        r += num_progs


def triton_fill_decode_graph_entry(
    static_input_ids: torch.Tensor,
    input_ids: torch.Tensor,
    static_positions: torch.Tensor,
    positions: torch.Tensor,
    static_slot_mapping: torch.Tensor,
    slot_mapping: torch.Tensor,
    static_kv_lens: torch.Tensor,
    kv_lens: torch.Tensor,
    static_table: torch.Tensor,
    block_table: torch.Tensor,
    pages: int,
    page_size: int,
    max_query_len: int,
) -> bool:
    """Fuse all 14 eager static-input copy/fill/mask ops in DecodeAclGraphRunner._fill_entry.

    Returns ``True`` if handled in 1 Triton launch, else ``False`` to fall back.
    """
    device = static_input_ids.device
    tensors = (
        static_input_ids,
        input_ids,
        static_positions,
        positions,
        static_slot_mapping,
        slot_mapping,
        static_kv_lens,
        kv_lens,
        static_table,
        block_table,
    )
    if device.type != "npu" or any(
        t.device != device or t.dtype not in _INT_DTYPES or not t.is_contiguous() for t in tensors
    ):
        return False
    if (
        static_input_ids.ndim != 1
        or input_ids.ndim != 1
        or static_positions.ndim != 1
        or positions.ndim != 1
        or static_slot_mapping.ndim != 1
        or slot_mapping.ndim != 1
        or static_kv_lens.ndim != 1
        or kv_lens.ndim != 1
        or static_table.ndim != 2
        or block_table.ndim != 2
    ):
        return False
    batch_size = input_ids.shape[0]
    padded_batch = static_input_ids.shape[0]
    seq_count = block_table.shape[0]
    padded_seqs = static_table.shape[0]
    src_cols = block_table.shape[1]
    dst_cols = static_table.shape[1]
    if (
        batch_size <= 0
        or padded_batch < batch_size
        or positions.shape[0] != batch_size
        or static_positions.shape[0] != padded_batch
        or slot_mapping.shape[0] != batch_size
        or static_slot_mapping.shape[0] != padded_batch
        or seq_count <= 0
        or padded_seqs < seq_count
        or kv_lens.shape[0] != seq_count
        or static_kv_lens.shape[0] != padded_seqs
        or pages < 0
        or pages > src_cols
        or pages > dst_cols
        or page_size <= 0
    ):
        return False

    grid = (min(_NUM_VECTOR_CORES, max(1, padded_seqs)),)
    _fill_decode_entry_all_kernel[grid](
        static_input_ids,
        input_ids,
        static_positions,
        positions,
        static_slot_mapping,
        slot_mapping,
        static_kv_lens,
        kv_lens,
        static_table,
        block_table,
        batch_size,
        padded_batch,
        seq_count,
        padded_seqs,
        pages,
        src_cols,
        dst_cols,
        page_size,
        max_query_len,
        mask_by_kv=(seq_count > 1),
        BLOCK_B=256,
        BLOCK_C=1024,
    )
    return True


def triton_fill_table_and_slots(
    dst_table: torch.Tensor,
    src_table: torch.Tensor,
    dst_slots: torch.Tensor,
    src_slots: torch.Tensor,
    pad_page: int,
) -> bool:
    """Fuse mirrored shared Full-Attention table + slot copy and padding into 1 launch."""
    device = dst_table.device
    tensors = (dst_table, src_table, dst_slots, src_slots)
    if device.type != "npu" or any(
        t.device != device or t.dtype not in _INT_DTYPES or not t.is_contiguous() for t in tensors
    ):
        return False
    if dst_table.ndim != 2 or src_table.ndim != 2 or dst_slots.ndim != 1 or src_slots.ndim != 1:
        return False
    num_reqs, src_cols = src_table.shape
    padded_reqs, dst_cols = dst_table.shape
    batch_size = src_slots.shape[0]
    padded_batch = dst_slots.shape[0]
    if num_reqs <= 0 or padded_reqs < num_reqs or batch_size <= 0 or padded_batch < batch_size or dst_cols <= 0:
        return False

    copy_cols = min(src_cols, dst_cols)
    grid = (min(_NUM_VECTOR_CORES, max(1, padded_reqs)),)
    _fill_table_and_slots_kernel[grid](
        dst_table,
        src_table,
        dst_slots,
        src_slots,
        num_reqs,
        padded_reqs,
        copy_cols,
        src_cols,
        dst_cols,
        batch_size,
        padded_batch,
        int(pad_page),
        BLOCK_C=1024,
        BLOCK_S=256,
    )
    return True
