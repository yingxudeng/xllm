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

"""Fused Ascend Triton row-sharding and padding zero-fill for CP prefill."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MIN_SHARD_BYTES = 12 * 1024 * 1024
_MIN_ZERO_FILL_BYTES = 24 * 1024 * 1024
_BLOCK_WORDS = 2048


@triton.jit
def _cp_shard_rows_i32_kernel(
    src_ptr,
    idx_ptr,
    valid_ptr,
    dst_ptr,
    num_local,
    row_words,
    BLOCK_W: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    w_base = tl.arange(0, BLOCK_W)
    for dst_row in range(pid, num_local, NUM_PROGS):
        is_valid = tl.load(valid_ptr + dst_row).to(tl.int32) != 0
        src_row = tl.load(idx_ptr + dst_row).to(tl.int64)
        src_base = src_row * row_words
        dst_base = dst_row * row_words
        w_start = 0
        while w_start < row_words:
            w_offs = w_start + w_base
            w_mask = w_offs < row_words
            vals = tl.load(src_ptr + src_base + w_offs, mask=w_mask, other=0)
            vals = tl.where(is_valid, vals, 0)
            tl.store(dst_ptr + dst_base + w_offs, vals, mask=w_mask)
            w_start += BLOCK_W


@triton.jit
def _cp_zero_fill_rows_i32_kernel(
    src_ptr,
    valid_ptr,
    dst_ptr,
    num_local,
    row_words,
    BLOCK_W: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    w_base = tl.arange(0, BLOCK_W)
    for row in range(pid, num_local, NUM_PROGS):
        is_valid = tl.load(valid_ptr + row).to(tl.int32) != 0
        base = row * row_words
        w_start = 0
        while w_start < row_words:
            w_offs = w_start + w_base
            w_mask = w_offs < row_words
            vals = tl.load(src_ptr + base + w_offs, mask=w_mask, other=0)
            vals = tl.where(is_valid, vals, 0)
            tl.store(dst_ptr + base + w_offs, vals, mask=w_mask)
            w_start += BLOCK_W


def triton_cp_shard_rows(
    x: torch.Tensor,
    shard_gather_index: torch.Tensor,
    shard_valid_mask: torch.Tensor,
) -> torch.Tensor | None:
    """Fuse ``x.index_select(0, idx).masked_fill(~valid, 0)`` into one NPU pass.

    Clears padding rows unconditionally at the raw bit level (safe for NaN/Inf
    in gathered row 0). Returns ``None`` when inputs do not qualify so callers
    fall back to PyTorch with zero regressions.
    """
    if (
        x.device.type != "npu"
        or x.ndim < 2
        or not x.is_contiguous()
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.int32, torch.int64)
        or shard_gather_index.device != x.device
        or shard_valid_mask.device != x.device
        or shard_valid_mask.dtype != torch.bool
    ):
        return None
    num_local = int(shard_gather_index.numel())
    if num_local <= 0 or shard_valid_mask.shape != (num_local,) or x.shape[0] <= 0:
        return None
    row_elems = int(x.numel() // x.shape[0])
    row_bytes = row_elems * x.element_size()
    if row_bytes <= 0 or row_bytes % 4 != 0 or num_local * row_bytes < _MIN_SHARD_BYTES:
        return None

    row_words = row_bytes // 4
    num_progs = min(_NUM_VECTOR_CORES, num_local)
    out = torch.empty((num_local, *x.shape[1:]), dtype=x.dtype, device=x.device)
    _cp_shard_rows_i32_kernel[(num_progs,)](
        x.view(torch.int32),
        shard_gather_index.contiguous(),
        shard_valid_mask.contiguous().view(torch.uint8),
        out.view(torch.int32),
        num_local,
        row_words,
        BLOCK_W=_BLOCK_WORDS,
        NUM_PROGS=num_progs,
    )
    return out


def triton_cp_zero_fill_local_rows(
    x: torch.Tensor,
    shard_valid_mask: torch.Tensor,
    *,
    leading_seq_dim: bool,
) -> torch.Tensor | None:
    """Fuse ``x.masked_fill(~valid, 0)`` into one NPU pass for large CP tensors."""
    if (
        x.device.type != "npu"
        or not x.is_contiguous()
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.int32, torch.int64)
        or shard_valid_mask.device != x.device
        or shard_valid_mask.dtype != torch.bool
    ):
        return None
    if leading_seq_dim:
        if x.ndim < 3 or x.shape[0] != 1:
            return None
        num_local = int(x.shape[1])
    else:
        if x.ndim < 2:
            return None
        num_local = int(x.shape[0])
    if num_local <= 0 or shard_valid_mask.shape != (num_local,):
        return None
    row_elems = int(x.numel() // num_local)
    row_bytes = row_elems * x.element_size()
    if row_bytes <= 0 or row_bytes % 4 != 0 or num_local * row_bytes < _MIN_ZERO_FILL_BYTES:
        return None

    row_words = row_bytes // 4
    num_progs = min(_NUM_VECTOR_CORES, num_local)
    out = torch.empty_like(x)
    _cp_zero_fill_rows_i32_kernel[(num_progs,)](
        x.view(torch.int32),
        shard_valid_mask.contiguous().view(torch.uint8),
        out.view(torch.int32),
        num_local,
        row_words,
        BLOCK_W=_BLOCK_WORDS,
        NUM_PROGS=num_progs,
    )
    return out
