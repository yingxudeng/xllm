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

"""Fused Ascend Triton local-shard multimodal packing kernel for MiniMax-H3 DiT."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MIN_PACK_BYTES = 2 * 1024 * 1024  # 2 MiB (verified crossover on Ascend 910 A3)


@triton.jit
def _pack_3mod_local_i32_kernel(
    out_ptr,
    t_ptr,
    t_idx_ptr,
    n_t,
    v_ptr,
    v_idx_ptr,
    n_v,
    a_ptr,
    a_idx_ptr,
    n_a,
    start,
    rows,
    cols_i32,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    c_offs = tl.arange(0, BLOCK_C)
    end = start + rows

    i = pid
    while i < n_t:
        g = tl.load(t_idx_ptr + i).to(tl.int64)
        if g >= start and g < end:
            dst = g - start
            s_base = t_ptr + i.to(tl.int64) * cols_i32
            d_base = out_ptr + dst * cols_i32
            col = 0
            while col < cols_i32:
                offs = col + c_offs
                mask = offs < cols_i32
                tl.store(d_base + offs, tl.load(s_base + offs, mask=mask, other=0), mask=mask)
                col += BLOCK_C
        i += num_progs

    i = pid
    while i < n_v:
        g = tl.load(v_idx_ptr + i).to(tl.int64)
        if g >= start and g < end:
            dst = g - start
            s_base = v_ptr + i.to(tl.int64) * cols_i32
            d_base = out_ptr + dst * cols_i32
            col = 0
            while col < cols_i32:
                offs = col + c_offs
                mask = offs < cols_i32
                tl.store(d_base + offs, tl.load(s_base + offs, mask=mask, other=0), mask=mask)
                col += BLOCK_C
        i += num_progs

    i = pid
    while i < n_a:
        g = tl.load(a_idx_ptr + i).to(tl.int64)
        if g >= start and g < end:
            dst = g - start
            s_base = a_ptr + i.to(tl.int64) * cols_i32
            d_base = out_ptr + dst * cols_i32
            col = 0
            while col < cols_i32:
                offs = col + c_offs
                mask = offs < cols_i32
                tl.store(d_base + offs, tl.load(s_base + offs, mask=mask, other=0), mask=mask)
                col += BLOCK_C
        i += num_progs


def triton_pack_local_modalities(
    text: torch.Tensor,
    text_indices: torch.Tensor,
    video: torch.Tensor,
    video_indices: torch.Tensor,
    audio: torch.Tensor,
    audio_indices: torch.Tensor,
    start: int,
    rows: int,
    padded_rows: int,
) -> torch.Tensor | None:
    """Scatter text/video/audio modalities directly into the local ``[1, rows, H]`` shard.

    Replaces allocating a full ``[1, padded_rows, H]`` buffer, running three slow
    ``index_copy_(1, ...)`` calls, and narrowing ``[start : start + rows]`` with a
    single persistent 48-VectorCore ``int32`` Triton pass writing only local rows.
    Returns ``None`` to fall back when preconditions or byte thresholds are unmet.
    """
    device = text.device
    if (
        device.type != "npu"
        or video.device != device
        or audio.device != device
        or text_indices.device != device
        or video_indices.device != device
        or audio_indices.device != device
    ):
        return None
    if (
        text.ndim != 3
        or video.ndim != 3
        or audio.ndim != 3
        or text.shape[0] != 1
        or video.shape[0] != 1
        or audio.shape[0] != 1
        or video.shape[2] != text.shape[2]
        or audio.shape[2] != text.shape[2]
        or video.dtype != text.dtype
        or audio.dtype != text.dtype
    ):
        return None
    if (
        text_indices.ndim != 1
        or video_indices.ndim != 1
        or audio_indices.ndim != 1
        or text_indices.dtype not in (torch.int32, torch.int64)
        or video_indices.dtype not in (torch.int32, torch.int64)
        or audio_indices.dtype not in (torch.int32, torch.int64)
    ):
        return None
    n_t, n_v, n_a = text.shape[1], video.shape[1], audio.shape[1]
    if (
        text_indices.shape[0] != n_t
        or video_indices.shape[0] != n_v
        or audio_indices.shape[0] != n_a
        or start < 0
        or rows <= 0
        or start + rows > padded_rows
    ):
        return None
    if not (
        text.is_contiguous()
        and video.is_contiguous()
        and audio.is_contiguous()
        and text_indices.is_contiguous()
        and video_indices.is_contiguous()
        and audio_indices.is_contiguous()
    ):
        return None

    hidden_dim = text.shape[2]
    row_bytes = hidden_dim * text.element_size()
    if row_bytes <= 0 or (row_bytes % 4) != 0:
        return None
    if padded_rows * row_bytes < _MIN_PACK_BYTES:
        return None

    cols_i32 = row_bytes // 4
    block_c = 4096 if cols_i32 >= 4096 else 2048
    out = text.new_zeros((1, rows, hidden_dim))
    _pack_3mod_local_i32_kernel[(_NUM_VECTOR_CORES,)](
        out.view(torch.int32),
        text.view(torch.int32),
        text_indices,
        n_t,
        video.view(torch.int32),
        video_indices,
        n_v,
        audio.view(torch.int32),
        audio_indices,
        n_a,
        start,
        rows,
        cols_i32,
        BLOCK_C=block_c,
    )
    return out
