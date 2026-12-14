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
"""Fused Ascend Triton kernel for GLM-5.3-Flash kPool append_causal_tail."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_PERSISTENT_PROGS = 48
_BLOCK_W = 512
_MAX_EXACT_FP32_WIDTH = 1 << 23


@triton.jit
def _append_causal_tail_pack_keys_kernel(
    sel_ptr,
    pos_ptr,
    comb_ptr,
    keys_ptr,
    n_rows,
    k_cols,
    out_cols,
    rate: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    w_tiles = tl.cdiv(out_cols, BLOCK_W)
    total_tiles = n_rows * w_tiles
    width_f = out_cols.to(tl.float32)

    for tile_id in range(pid, total_tiles, num_progs):
        row = tile_id // w_tiles
        tile_w = tile_id % w_tiles
        col_offs = tile_w * BLOCK_W + tl.arange(0, BLOCK_W)
        in_bounds = col_offs < out_cols
        in_sel = col_offs < k_cols

        sel_vals = tl.load(sel_ptr + row * k_cols + col_offs, mask=in_sel, other=-1).to(tl.int64)
        pos = tl.load(pos_ptr + row).to(tl.int64)
        tail_start = ((pos + 1) // rate) * rate
        tail_val = tail_start + (col_offs - k_cols).to(tl.int64)
        tail_val = tl.where((pos >= 0) & (tail_val <= pos), tail_val, -1)

        val = tl.where(in_sel, sel_vals, tail_val)
        key = col_offs.to(tl.float32) + tl.where(val < 0, width_f, 0.0)

        out_base = row * out_cols + col_offs
        tl.store(comb_ptr + out_base, val, mask=in_bounds)
        tl.store(keys_ptr + out_base, key, mask=in_bounds)


def supports_triton_append_causal_tail(
    selected_indices: torch.Tensor,
    query_positions: torch.Tensor,
    rate: int,
) -> bool:
    """Return whether the fused Ascend Triton append_causal_tail kernel applies."""
    tail_width = rate - 1
    if (
        tail_width <= 0
        or selected_indices.device.type != "npu"
        or query_positions.device != selected_indices.device
        or selected_indices.ndim < 1
        or selected_indices.shape[:-1] != query_positions.shape
        or selected_indices.dtype not in (torch.int32, torch.int64)
        or query_positions.dtype not in (torch.int32, torch.int64)
        or query_positions.numel() == 0
    ):
        return False
    out_cols = selected_indices.shape[-1] + tail_width
    return 0 < out_cols <= _MAX_EXACT_FP32_WIDTH


def triton_append_causal_tail(
    selected_indices: torch.Tensor,
    query_positions: torch.Tensor,
    rate: int,
) -> torch.Tensor:
    """Fuse causal tail generation, concat, and stable-pack key building in one Triton launch."""
    tail_width = rate - 1
    sel = selected_indices.contiguous()
    pos = query_positions.contiguous()
    lead_shape = sel.shape[:-1]
    k_cols = int(sel.shape[-1])
    out_cols = k_cols + tail_width
    n_rows = int(pos.numel())

    combined = torch.empty((n_rows, out_cols), dtype=torch.int64, device=sel.device)
    pack_keys = torch.empty((n_rows, out_cols), dtype=torch.float32, device=sel.device)

    w_tiles = triton.cdiv(out_cols, _BLOCK_W)
    grid = (min(n_rows * w_tiles, _MAX_PERSISTENT_PROGS),)
    _append_causal_tail_pack_keys_kernel[grid](
        sel.view(n_rows, k_cols),
        pos.view(n_rows),
        combined,
        pack_keys,
        n_rows,
        k_cols,
        out_cols,
        rate=rate,
        BLOCK_W=_BLOCK_W,
    )
    pack_order = torch.sort(pack_keys, dim=-1).indices
    return torch.gather(combined, dim=-1, index=pack_order.to(torch.int32)).view(*lead_shape, out_cols)
