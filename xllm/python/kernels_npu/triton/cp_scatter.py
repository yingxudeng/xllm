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

"""Fused Ascend Triton CP row scatter and padding fill kernel."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MIN_SCATTER_BYTES = 2 * 1024 * 1024


@triton.jit
def _cp_scatter_fill_i32_kernel(
    out_ptr,
    src_ptr,
    idx_ptr,
    valid_mask_ptr,
    num_real,
    num_local,
    cols_i32,
    fill_i32,
    has_pad: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    c_offs = tl.arange(0, BLOCK_C)

    # Scatter every real row once into its local CP slot.
    m = pid
    while m < num_real:
        dst = tl.load(idx_ptr + m).to(tl.int64)
        s_base = src_ptr + m.to(tl.int64) * cols_i32
        d_base = out_ptr + dst * cols_i32
        col = 0
        while col < cols_i32:
            offs = col + c_offs
            mask = offs < cols_i32
            val = tl.load(s_base + offs, mask=mask, other=0)
            tl.store(d_base + offs, val, mask=mask)
            col += BLOCK_C
        m += num_progs

    # Fill only padding rows once (avoids full-buffer zero/fill + overwrite).
    if has_pad:
        fill_vec = tl.full([BLOCK_C], fill_i32, dtype=tl.int32)
        r = pid
        while r < num_local:
            valid = tl.load(valid_mask_ptr + r)
            if valid == 0:
                d_base = out_ptr + r.to(tl.int64) * cols_i32
                col = 0
                while col < cols_i32:
                    offs = col + c_offs
                    mask = offs < cols_i32
                    tl.store(d_base + offs, fill_vec, mask=mask)
                    col += BLOCK_C
            r += num_progs


def _is_capturing() -> bool:
    is_cap = getattr(torch.npu, "is_current_stream_capturing", None)
    return bool(is_cap is not None and is_cap())


def triton_cp_scatter_rows(
    src: torch.Tensor,
    query_index: torch.Tensor,
    total_local: int,
    valid_mask: torch.Tensor | None = None,
    fill_value: int = 0,
) -> torch.Tensor | None:
    """Scatter CP real-query rows into a ``[total_local, ...]`` tensor in 1 pass.

    Replaces ``out = full/zeros(total_local, ...); out.index_copy_(0, query_index, src)``
    with a single vectorized ``int32`` Triton pass that writes each real row once
    and fills only padding rows where ``valid_mask`` is ``False``.
    Returns ``None`` to fall back when preconditions or byte thresholds are unmet.
    """
    device = src.device
    if device.type != "npu" or query_index.device != device:
        return None
    if src.ndim < 2 or query_index.ndim != 1 or query_index.dtype not in (torch.int32, torch.int64):
        return None
    num_real = src.shape[0]
    if num_real <= 0 or total_local < num_real or query_index.shape[0] != num_real:
        return None
    if not (src.is_contiguous() and query_index.is_contiguous()):
        return None

    has_pad = num_real < total_local
    if has_pad:
        if (
            valid_mask is None
            or valid_mask.device != device
            or valid_mask.ndim != 1
            or valid_mask.shape[0] != total_local
            or valid_mask.dtype != torch.bool
            or not valid_mask.is_contiguous()
        ):
            return None
        if fill_value != 0 and not (src.dtype == torch.int32 and -(2**31) <= fill_value < 2**31):
            return None

    row_elems = src.numel() // num_real
    row_bytes = row_elems * src.element_size()
    if row_bytes <= 0 or (row_bytes % 4) != 0:
        return None

    total_bytes = total_local * row_bytes
    if total_bytes < _MIN_SCATTER_BYTES and not _is_capturing():
        return None

    cols_i32 = row_bytes // 4
    out = torch.empty((total_local, *src.shape[1:]), dtype=src.dtype, device=device)
    out_i32 = out.reshape(total_local, row_elems).view(torch.int32)
    src_i32 = src.reshape(num_real, row_elems).view(torch.int32)
    mask_arg = valid_mask if has_pad else query_index
    block_c = 4096 if cols_i32 >= 4096 else 2048
    grid = (min(_NUM_VECTOR_CORES, total_local),)
    _cp_scatter_fill_i32_kernel[grid](
        out_i32,
        src_i32,
        query_index,
        mask_arg,
        num_real,
        total_local,
        cols_i32,
        int(fill_value),
        has_pad=has_pad,
        BLOCK_C=block_c,
    )
    return out
