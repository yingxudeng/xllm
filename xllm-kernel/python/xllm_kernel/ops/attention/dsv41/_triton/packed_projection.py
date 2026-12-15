# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Copy the two feature ranges of a packed projection into contiguous row-major tensors."""

import torch
import triton
import triton.language as tl

_PERSISTENT_NUM_PROGRAMS = 48
_PERSISTENT_MIN_ROWS = 64


@triton.jit(do_not_specialize=["num_rows"])
def _split_packed_projection_kernel(
    packed,
    query,
    kv,
    num_rows,
    QUERY_WIDTH: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
    active = rows[:, None] < num_rows
    width: tl.constexpr = QUERY_WIDTH + KV_WIDTH
    offsets = rows[:, None].to(tl.int64)
    values = tl.load(packed + offsets * width + cols[None, :], active & (cols[None, :] < width), 0)
    tl.store(query + offsets * QUERY_WIDTH + cols[None, :], values, active & (cols[None, :] < QUERY_WIDTH))
    tl.store(
        kv + offsets * KV_WIDTH + (cols[None, :] - QUERY_WIDTH),
        values,
        active & (cols[None, :] >= QUERY_WIDTH) & (cols[None, :] < width),
    )


@triton.jit(do_not_specialize=["num_rows"])
def _split_packed_projection_persistent_kernel(
    packed,
    query,
    kv,
    num_rows,
    QUERY_WIDTH: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    Q_COLS: tl.constexpr,
    KV_COLS: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_row_tiles = tl.cdiv(num_rows, ROWS)
    width: tl.constexpr = QUERY_WIDTH + KV_WIDTH
    row_arange = tl.arange(0, ROWS)
    q_cols = tl.arange(0, Q_COLS)
    q_mask = q_cols[None, :] < QUERY_WIDTH
    kv_cols = tl.arange(0, KV_COLS)
    kv_mask = kv_cols[None, :] < KV_WIDTH

    for tile_id in range(pid, num_row_tiles, NUM_PROGRAMS):
        rows = tile_id * ROWS + row_arange
        active = rows[:, None] < num_rows
        offsets = rows[:, None].to(tl.int64)
        q_vals = tl.load(
            packed + offsets * width + q_cols[None, :],
            mask=active & q_mask,
            other=0,
        )
        tl.store(query + offsets * QUERY_WIDTH + q_cols[None, :], q_vals, mask=active & q_mask)
        kv_vals = tl.load(
            packed + offsets * width + (QUERY_WIDTH + kv_cols[None, :]),
            mask=active & kv_mask,
            other=0,
        )
        tl.store(kv + offsets * KV_WIDTH + kv_cols[None, :], kv_vals, mask=active & kv_mask)


def split_packed_projection(packed: torch.Tensor, query_width: int) -> tuple[torch.Tensor, torch.Tensor]:
    num_rows, width = packed.shape
    kv_width = width - query_width
    if num_rows <= 1:
        return packed[:, :query_width], packed[:, query_width:]
    query = packed.new_empty((num_rows, query_width))
    kv = packed.new_empty((num_rows, kv_width))
    if num_rows >= _PERSISTENT_MIN_ROWS and query_width <= 2048 and kv_width <= 2048:
        q_cols = 1 << (query_width - 1).bit_length()
        kv_cols = 1 << (kv_width - 1).bit_length()
        rows_per_tile = 16 if num_rows >= 256 else 8
        grid = (min(_PERSISTENT_NUM_PROGRAMS, triton.cdiv(num_rows, rows_per_tile)),)
        _split_packed_projection_persistent_kernel[grid](
            packed,
            query,
            kv,
            num_rows,
            query_width,
            kv_width,
            rows_per_tile,
            q_cols,
            kv_cols,
            _PERSISTENT_NUM_PROGRAMS,
        )
        return query, kv
    cols = min(triton.next_power_of_2(width), 2048)
    grid = (triton.cdiv(num_rows, 8), triton.cdiv(width, cols))
    _split_packed_projection_kernel[grid](packed, query, kv, num_rows, query_width, kv_width, 8, cols)
    return query, kv
