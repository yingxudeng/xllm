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
"""Prepare private sliding-window KV pages for a block of queries without updating the committed ring."""

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48


@triton.jit(do_not_specialize=["batch", "table_rows", "columns"])
def _private_swa_metadata_kernel(
    seq_lens,
    table,
    slots,
    positions,
    lengths,
    sequence_lengths,
    private_pages,
    batch,
    table_rows,
    columns,
    TABLE_COLS: tl.constexpr,
    WIDTH: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGES: tl.constexpr,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    lane = tl.arange(0, TILE)
    span: tl.constexpr = WINDOW + WIDTH
    owner = pid
    while owner < batch:
        length = tl.load(seq_lens + owner).to(tl.int32)
        prefix = length - WIDTH
        history = prefix - WINDOW + lane
        index = tl.maximum(history, 0)
        column = (index // BLOCK) % columns
        block = tl.load(table + owner * table_rows + column * TABLE_COLS, lane < WINDOW, 0)
        slot = tl.maximum(block, 0).to(tl.int64) * BLOCK + (index % BLOCK)
        tl.store(slots + owner * WINDOW + lane, tl.where(history >= 0, slot, -1), lane < WINDOW)
        tl.store(private_pages + owner * PAGES + lane, owner * PAGES + lane, lane < PAGES)
        tl.store(sequence_lengths + owner, tl.where(length > 0, span, 0))
        start = tl.minimum(tl.maximum(WINDOW - prefix, 0), span)
        pos = start + lane
        pos_values = tl.where((length > 0) & (pos < span), pos, -1)
        len_value = span - start
        base_row = owner * WIDTH
        for query in tl.static_range(WIDTH):
            tl.store(positions + (base_row + query) * TOPK + lane, pos_values, lane < TOPK)
            tl.store(lengths + (base_row + query), len_value)
        owner += num_progs


def private_swa_metadata(
    seq_lens: torch.Tensor, table: torch.Tensor, width: int, window: int, block: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = seq_lens.numel()
    pages = triton.cdiv(window + width, block)
    topk = triton.cdiv(window + width, 128) * 128
    slots = seq_lens.new_empty((batch, window), dtype=torch.int64)
    positions = seq_lens.new_empty((batch * width, 1, topk), dtype=torch.int32)
    lengths = positions.new_empty((batch * width, 1))
    seq_lengths = positions.new_empty((batch,))
    private_pages = positions.new_empty((batch, pages))
    if batch == 0 or width == 0:
        return slots, positions, lengths, seq_lengths, private_pages
    _private_swa_metadata_kernel[(min(_NUM_VECTOR_CORES, batch),)](
        seq_lens,
        table,
        slots,
        positions,
        lengths,
        seq_lengths,
        private_pages,
        batch,
        table.stride(0),
        max(1, table.size(1)),
        table.stride(1),
        width,
        window,
        block,
        pages,
        topk,
        triton.next_power_of_2(topk),
    )
    return slots, positions, lengths, seq_lengths, private_pages


@triton.jit(do_not_specialize=["batch", "kv_batch", "kv_row", "capacity"])
def _private_swa_pack_kernel(
    ring,
    kv,
    slots,
    cache,
    batch,
    kv_batch,
    kv_row,
    capacity,
    KV_COL: tl.constexpr,
    WINDOW: tl.constexpr,
    WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    tiles_per_owner: tl.constexpr = (WINDOW + WIDTH + ROWS - 1) // ROWS
    total_tiles = batch * tiles_per_owner
    col = tl.arange(0, DIM)
    row_lanes = tl.arange(0, ROWS)
    tile = pid
    while tile < total_tiles:
        owner = tile // tiles_per_owner
        tile_idx = tile - owner * tiles_per_owner
        row_start = tile_idx * ROWS
        row = row_start + row_lanes
        in_span = row < (WINDOW + WIDTH)
        dst = (owner.to(tl.int64) * capacity + row)[:, None] * DIM + col[None, :]
        if row_start + ROWS <= WINDOW:
            slot = tl.load(slots + owner * WINDOW + row, in_span, -1)
            value = tl.load(ring + tl.maximum(slot, 0)[:, None] * DIM + col[None, :], (slot >= 0)[:, None], 0)
            tl.store(cache + dst, value, in_span[:, None])
        elif row_start >= WINDOW:
            value = tl.load(
                kv + owner * kv_batch + (row[:, None] - WINDOW) * kv_row + col[None, :] * KV_COL,
                in_span[:, None],
                0,
            )
            tl.store(cache + dst, value, in_span[:, None])
        else:
            slot = tl.load(slots + owner * WINDOW + row, row < WINDOW, -1)
            past = tl.load(ring + tl.maximum(slot, 0)[:, None] * DIM + col[None, :], (slot >= 0)[:, None], 0)
            current = tl.load(
                kv + owner * kv_batch + (row[:, None] - WINDOW) * kv_row + col[None, :] * KV_COL,
                ((row >= WINDOW) & in_span)[:, None],
                0,
            )
            tl.store(cache + dst, tl.where((row < WINDOW)[:, None], past, current), in_span[:, None])
        tile += num_progs


def pack_private_swa(ring: torch.Tensor, kv: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor) -> None:
    batch, window = slots.shape
    if batch == 0:
        return
    current = kv.view(batch, -1, cache.size(-1))
    width = current.size(1)
    if window + width == 0:
        return
    dim = cache.size(-1)
    rows = 32 if dim <= 512 else 16 if dim <= 1024 else 8
    total_tiles = batch * triton.cdiv(window + width, rows)
    _private_swa_pack_kernel[(min(_NUM_VECTOR_CORES, total_tiles),)](
        ring.view(-1, dim),
        current,
        slots,
        cache,
        batch,
        current.stride(0),
        current.stride(1),
        cache.size(1),
        current.stride(2),
        window,
        width,
        dim,
        rows,
    )
