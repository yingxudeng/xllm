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

"""Fused NPU Triton / AICore helpers for DeepSeek-V4.1 CSA2 candidate block selection and top-k picking."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
# IEEE-754 float32 represents every non-negative integer <= 2^24 exactly.
_MAX_EXACT_FP32_INDEX = 1 << 24


@triton.jit(do_not_specialize=["num_rows", "width", "num_blocks"])
def _block_amax_with_last_inf_kernel(
    score_ptr,
    compress_lens_ptr,
    blocks_ptr,
    num_rows,
    width,
    num_blocks,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_PAD: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    """Compute per-block max over [num_rows, width] without padding copies, pinning last block to +inf."""
    pid = tl.program_id(0)
    total_work = num_rows * num_blocks
    offs = tl.arange(0, BLOCK_PAD).to(tl.int32)
    in_blk = offs < BLOCK_SIZE
    for work in range(pid, total_work, NUM_PROGRAMS):
        r = work // num_blocks
        b = work % num_blocks
        r64 = r.to(tl.int64)
        c_len = tl.load(compress_lens_ptr + r64).to(tl.int32)
        last_blk = (c_len - 1) // BLOCK_SIZE if c_len >= 1 else -1
        if b == last_blk:
            val = float("inf")
        else:
            col = b * BLOCK_SIZE + offs
            m = in_blk & (col < width)
            s = tl.load(score_ptr + r64 * width + col, mask=m, other=float("-inf"))
            val = tl.max(s, axis=0)
        tl.store(blocks_ptr + r64 * num_blocks + b, val)


def triton_select_candidate_blocks(
    score: torch.Tensor,
    compress_lens: torch.Tensor,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Fast NPU candidate-block mask avoiding F.pad copies and AI_CPU bool repeat_interleave."""
    width = score.size(-1)
    lead_shape = score.shape[:-1]
    if width == 0 or score.numel() == 0:
        return torch.empty(score.shape, dtype=torch.bool, device=score.device)
    score_2d = score.contiguous().reshape(-1, width)
    lens_1d = compress_lens.contiguous().reshape(-1)
    num_rows = score_2d.size(0)
    num_blocks = (width + block_size - 1) // block_size
    blocks = torch.empty((num_rows, num_blocks), dtype=score_2d.dtype, device=score_2d.device)
    grid = (min(_NUM_VECTOR_CORES, num_rows * num_blocks),)
    _block_amax_with_last_inf_kernel[grid](
        score_2d,
        lens_1d,
        blocks,
        num_rows,
        width,
        num_blocks,
        BLOCK_SIZE=block_size,
        BLOCK_PAD=triton.next_power_of_2(block_size),
        NUM_PROGRAMS=_NUM_VECTOR_CORES,
    )
    top = blocks.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(blocks, dtype=torch.bool).scatter_(-1, top.indices, top.values > float("-inf"))
    expanded = keep.unsqueeze(-1).expand(-1, -1, block_size).reshape(num_rows, num_blocks * block_size)
    if width % block_size != 0:
        expanded = expanded[..., :width]
    return expanded.contiguous().view(*lead_shape, width)


def npu_pick_sorted_topk_indices(
    score: torch.Tensor,
    topk: int,
    offset: int,
) -> torch.Tensor:
    """Pick top-k indices sorted ascending with AICore topk + FP32 sort instead of AI_CPU argsort/int64 sort."""
    top_vals, top_idxs = torch.topk(score, k=topk, dim=-1, largest=True, sorted=False)
    sorted_f, perm = torch.sort(top_idxs.to(torch.float32), dim=-1)
    finite = torch.isfinite(top_vals.gather(-1, perm))
    return torch.where(finite, sorted_f.to(torch.int32) + offset, -1)


def can_use_npu_pick_sorted_topk(score: torch.Tensor, topk: int) -> bool:
    """Return True when AICore topk + exact FP32 index sorting is valid."""
    return (
        score.device.type == "npu"
        and topk > 0
        and 0 < score.size(-1) <= _MAX_EXACT_FP32_INDEX
        and score.dtype in (torch.float32, torch.float16, torch.bfloat16)
    )
