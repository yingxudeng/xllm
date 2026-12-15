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
"""Gather ring history and append current KV rows for V4.1 paged prefill attention."""

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48


@triton.jit(do_not_specialize=["pages"])
def _pack_prefill_swa_kernel(
    kv,
    ring,
    table,
    descriptors,
    output,
    pages,
    KV_ROW: tl.constexpr,
    KV_COL: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    TABLE_COL: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    tiles_per_page: tl.constexpr = (BLOCK + ROWS - 1) // ROWS
    total_tiles = pages * tiles_per_page
    col = tl.arange(0, DIM)
    tiles_per_prog = (total_tiles + num_progs - 1) // num_progs
    t_start = pid * tiles_per_prog
    t_end = tl.minimum(t_start + tiles_per_prog, total_tiles)
    for tile in range(t_start, t_end):
        page = tile // tiles_per_page
        row_start = (tile % tiles_per_page) * ROWS
        desc = descriptors + page * 6
        seq = tl.load(desc)
        rel_base = tl.load(desc + 1)
        history_start = tl.load(desc + 2)
        past = tl.load(desc + 3)
        input_start = tl.load(desc + 4)
        length = tl.load(desc + 5)
        row = row_start + tl.arange(0, ROWS)
        relative = rel_base + row
        in_block = row < BLOCK
        target = page.to(tl.int64) * BLOCK + row
        if rel_base + row_start + ROWS <= past:
            # Pure history tile: skip current KV loads entirely.
            position = history_start + relative
            column = position // BLOCK % TABLE_WIDTH
            physical = tl.load(table + seq * TABLE_ROW + column * TABLE_COL, in_block, 0)
            slot = tl.maximum(physical, 0).to(tl.int64) * BLOCK + position % BLOCK
            values = tl.load(ring + slot[:, None] * DIM + col[None, :], in_block[:, None], 0)
            tl.store(output + target[:, None] * DIM + col[None, :], values, in_block[:, None])
        elif rel_base + row_start >= past:
            # Pure current tile: skip block table and ring cache loads entirely.
            current = in_block & (relative < length)
            source = (input_start + relative - past).to(tl.int64)
            values = tl.load(kv + source[:, None] * KV_ROW + col[None, :] * KV_COL, current[:, None], 0)
            tl.store(output + target[:, None] * DIM + col[None, :], values, in_block[:, None])
        else:
            history = in_block & (relative < past)
            current = in_block & (relative >= past) & (relative < length)
            position = history_start + relative
            column = position // BLOCK % TABLE_WIDTH
            physical = tl.load(table + seq * TABLE_ROW + column * TABLE_COL, history, 0)
            slot = tl.maximum(physical, 0).to(tl.int64) * BLOCK + position % BLOCK
            old = tl.load(ring + slot[:, None] * DIM + col[None, :], history[:, None], 0)
            source = (input_start + relative - past).to(tl.int64)
            new = tl.load(kv + source[:, None] * KV_ROW + col[None, :] * KV_COL, current[:, None], 0)
            tl.store(
                output + target[:, None] * DIM + col[None, :],
                tl.where(history[:, None], old, new),
                in_block[:, None],
            )


def pack_prefill_swa(
    kv: torch.Tensor, ring: torch.Tensor, table: torch.Tensor, descriptors: torch.Tensor
) -> torch.Tensor:
    pages = descriptors.size(0)
    block, dim = ring.size(1), ring.size(-1)
    packed = ring.new_empty((pages, block, 1, dim))
    if pages == 0:
        return packed
    rows = 32 if block >= 32 else 8
    total_tiles = pages * triton.cdiv(block, rows)
    _pack_prefill_swa_kernel[(min(_NUM_VECTOR_CORES, total_tiles),)](
        kv,
        ring,
        table,
        descriptors,
        packed,
        pages,
        kv.stride(0),
        kv.stride(-1),
        *table.stride(),
        max(1, table.size(1)),
        block,
        dim,
        rows,
    )
    return packed
