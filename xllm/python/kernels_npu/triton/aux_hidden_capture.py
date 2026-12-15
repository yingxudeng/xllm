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
"""Persistent Ascend Triton kernel for strided auxiliary hidden-state capture."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_PERSISTENT_NUM_PROGRAMS = 48
_GRAPH_MIN_ROWS = 4
_EAGER_ADD_MIN_ELEMENTS = 20 * 1024 * 1024
_BLOCK_COL = 2048


@triton.jit(do_not_specialize=["num_rows", "slot_offset", "buf_stride", "hid_stride", "res_stride"])
def _aux_hidden_capture_kernel(
    hidden_ptr,
    residual_ptr,
    buf_ptr,
    num_rows,
    slot_offset,
    buf_stride,
    hid_stride,
    res_stride,
    HAS_RESIDUAL: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_COL: tl.constexpr,
    ROWS_PER_TILE: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    """Write ``hidden`` or ``hidden + residual`` straight into a strided capture slot."""
    pid = tl.program_id(0)
    num_row_tiles = tl.cdiv(num_rows, ROWS_PER_TILE)
    num_col_tiles = tl.cdiv(HIDDEN_SIZE, BLOCK_COL)
    total_tiles = num_row_tiles * num_col_tiles
    row_arange = tl.arange(0, ROWS_PER_TILE)
    col_arange = tl.arange(0, BLOCK_COL)
    for tile_id in range(pid, total_tiles, NUM_PROGRAMS):
        row_tile = tile_id // num_col_tiles
        col_tile = tile_id - row_tile * num_col_tiles
        rows = row_tile * ROWS_PER_TILE + row_arange
        cols = col_tile * BLOCK_COL + col_arange
        mask = (rows[:, None] < num_rows) & (cols[None, :] < HIDDEN_SIZE)
        rows64 = rows[:, None].to(tl.int64)
        vals = tl.load(hidden_ptr + rows64 * hid_stride + cols[None, :], mask=mask, other=0)
        if HAS_RESIDUAL:
            res = tl.load(residual_ptr + rows64 * res_stride + cols[None, :], mask=mask, other=0)
            vals = (vals.to(tl.float32) + res.to(tl.float32)).to(vals.dtype)
        tl.store(buf_ptr + rows64 * buf_stride + slot_offset + cols[None, :], vals, mask=mask)


def try_capture_aux_hidden_npu(
    hidden: torch.Tensor,
    residual: torch.Tensor | None,
    buffer: torch.Tensor,
    slot_id: int,
    *,
    in_graph: bool,
) -> bool:
    """Fuse strided auxiliary hidden-state capture into one Triton launch on NPU.

    Returns ``True`` when handled by the Triton kernel and ``False`` when the
    caller should fall back to standard PyTorch ``copy_`` / ``torch.add``.
    """
    if (
        hidden.dtype not in (torch.bfloat16, torch.float16)
        or buffer.dtype != hidden.dtype
        or hidden.stride(-1) != 1
        or buffer.stride(-1) != 1
    ):
        return False
    if residual is not None and (
        residual.dtype != hidden.dtype
        or residual.device != hidden.device
        or residual.shape != hidden.shape
        or residual.stride(-1) != 1
    ):
        return False

    hidden_size = hidden.shape[-1]
    numel = hidden.numel()
    if hidden_size <= 0 or numel == 0:
        return False
    num_rows = numel // hidden_size
    if in_graph:
        if num_rows < _GRAPH_MIN_ROWS:
            return False
    elif residual is None or numel < _EAGER_ADD_MIN_ELEMENTS:
        return False

    h2 = hidden.reshape(num_rows, hidden_size)
    b2 = buffer.reshape(num_rows, buffer.shape[-1])
    r2 = residual.reshape(num_rows, hidden_size) if residual is not None else h2
    rows_per_tile = 8 if num_rows >= 256 else 4
    total_tiles = triton.cdiv(num_rows, rows_per_tile) * triton.cdiv(hidden_size, _BLOCK_COL)
    grid = (min(_PERSISTENT_NUM_PROGRAMS, total_tiles),)
    _aux_hidden_capture_kernel[grid](
        h2,
        r2,
        b2,
        num_rows,
        slot_id * hidden_size,
        b2.stride(0),
        h2.stride(0),
        r2.stride(0),
        HAS_RESIDUAL=residual is not None,
        HIDDEN_SIZE=hidden_size,
        BLOCK_COL=_BLOCK_COL,
        ROWS_PER_TILE=rows_per_tile,
        NUM_PROGRAMS=_PERSISTENT_NUM_PROGRAMS,
    )
    return True


__all__ = ["try_capture_aux_hidden_npu"]
