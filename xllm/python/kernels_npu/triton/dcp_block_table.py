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
"""Fused Ascend Triton kernels for DCP local_seq_lens and expand_indexer_block_table."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_PERSISTENT_PROGS = 48
_SUPPORTED_EXPAND_DCP_SIZES = (1, 2, 4, 8)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@triton.jit
def _local_seq_lens_pow2_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    p_shift: tl.constexpr,
    l_shift: tl.constexpr,
    l_mask: tl.constexpr,
    rank_start: tl.constexpr,
    physical: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_blocks = tl.cdiv(n_elements, BLOCK)
    for blk in range(pid, num_blocks, num_progs):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        s = tl.load(in_ptr + offs, mask=mask, other=0)
        full_blocks = s >> l_shift
        rem = s & l_mask
        owned = tl.minimum(tl.maximum(rem - rank_start, 0), physical)
        out = (full_blocks << p_shift) + owned
        tl.store(out_ptr + offs, out, mask=mask)


@triton.jit
def _expand_indexer_bt_join_kernel(
    in_ptr,
    out_ptr,
    n_in,
    DCP_SIZE: tl.constexpr,
    BLOCK_IN: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_blocks = tl.cdiv(n_in, BLOCK_IN)
    out_block: tl.constexpr = BLOCK_IN * DCP_SIZE
    n_out = n_in * DCP_SIZE
    for blk in range(pid, num_blocks, num_progs):
        in_offs = blk * BLOCK_IN + tl.arange(0, BLOCK_IN)
        in_mask = in_offs < n_in
        v = tl.load(in_ptr + in_offs, mask=in_mask, other=-1)
        valid = v >= 0
        base = v * DCP_SIZE
        if DCP_SIZE == 1:
            flat = tl.where(valid, base, -1)
        elif DCP_SIZE == 2:
            v0 = tl.where(valid, base, -1)
            v1 = tl.where(valid, base + 1, -1)
            flat = tl.reshape(tl.join(v0, v1), (out_block,))
        elif DCP_SIZE == 4:
            v0 = tl.where(valid, base, -1)
            v1 = tl.where(valid, base + 1, -1)
            v2 = tl.where(valid, base + 2, -1)
            v3 = tl.where(valid, base + 3, -1)
            flat = tl.reshape(tl.join(tl.join(v0, v2), tl.join(v1, v3)), (out_block,))
        elif DCP_SIZE == 8:
            v0 = tl.where(valid, base, -1)
            v1 = tl.where(valid, base + 1, -1)
            v2 = tl.where(valid, base + 2, -1)
            v3 = tl.where(valid, base + 3, -1)
            v4 = tl.where(valid, base + 4, -1)
            v5 = tl.where(valid, base + 5, -1)
            v6 = tl.where(valid, base + 6, -1)
            v7 = tl.where(valid, base + 7, -1)
            e0 = tl.join(tl.join(v0, v4), tl.join(v2, v6))
            e1 = tl.join(tl.join(v1, v5), tl.join(v3, v7))
            flat = tl.reshape(tl.join(e0, e1), (out_block,))
        out_offs = blk * out_block + tl.arange(0, out_block)
        out_mask = out_offs < n_out
        tl.store(out_ptr + out_offs, flat, mask=out_mask)


def supports_triton_local_seq_lens(
    seq_lens: torch.Tensor,
    physical_block_size: int,
    dcp_size: int,
) -> bool:
    """Return whether power-of-two Ascend Triton local_seq_lens supports this input."""
    return (
        seq_lens.device.type == "npu"
        and seq_lens.dtype in (torch.int32, torch.int64)
        and seq_lens.numel() > 0
        and _is_power_of_two(physical_block_size)
        and _is_power_of_two(dcp_size)
    )


def triton_local_seq_lens(
    seq_lens: torch.Tensor,
    physical_block_size: int,
    dcp_size: int,
    dcp_rank: int,
) -> torch.Tensor:
    """Compute per-rank owned sequence lengths via bitwise shifts and masks."""
    src = seq_lens.contiguous()
    out = torch.empty_like(src)
    n = src.numel()
    logical = physical_block_size * dcp_size
    p_shift = physical_block_size.bit_length() - 1
    l_shift = logical.bit_length() - 1
    block = 256 if n <= 4096 else 1024
    grid = (min(triton.cdiv(n, block), _MAX_PERSISTENT_PROGS),)
    _local_seq_lens_pow2_kernel[grid](
        src,
        out,
        n,
        p_shift=p_shift,
        l_shift=l_shift,
        l_mask=logical - 1,
        rank_start=int(dcp_rank) * physical_block_size,
        physical=physical_block_size,
        BLOCK=block,
    )
    return out


def supports_triton_expand_indexer_block_table(
    logical_block_table: torch.Tensor,
    dcp_size: int,
) -> bool:
    """Return whether Ascend Triton tl.join expand_indexer_block_table supports this input."""
    return (
        logical_block_table.device.type == "npu"
        and logical_block_table.dim() == 2
        and logical_block_table.dtype in (torch.int32, torch.int64)
        and logical_block_table.numel() > 0
        and dcp_size in _SUPPORTED_EXPAND_DCP_SIZES
    )


def triton_expand_indexer_block_table(
    logical_block_table: torch.Tensor,
    dcp_size: int,
) -> torch.Tensor:
    """Expand a 2D logical indexer block table across DCP shards in one Triton launch."""
    src = logical_block_table.contiguous()
    rows, cols = src.shape
    out = torch.empty((rows, cols * dcp_size), dtype=src.dtype, device=src.device)
    n_in = src.numel()
    block_in = max(64, min(4096 // dcp_size, 1024))
    grid = (min(triton.cdiv(n_in, block_in), _MAX_PERSISTENT_PROGS),)
    _expand_indexer_bt_join_kernel[grid](
        src,
        out,
        n_in,
        DCP_SIZE=dcp_size,
        BLOCK_IN=block_in,
    )
    return out
