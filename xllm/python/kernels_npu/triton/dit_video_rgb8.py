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

"""Fused Ascend Triton video [-1, 1] -> [0, 255] uint8 RGB8 layout converter."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_BLOCK_PIXELS = 4096


@triton.jit
def _video_bcfhw_to_bfchw_rgb8_kernel(
    src_ptr,
    dst_ptr,
    num_channels,
    num_frames,
    plane_pixels,
    total_planes,
    BLOCK_P: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_per_plane = tl.cdiv(plane_pixels, BLOCK_P)
    total_tiles = total_planes * tiles_per_plane
    p_base = tl.arange(0, BLOCK_P)
    for tile_id in range(pid, total_tiles, NUM_PROGS):
        plane_id = tile_id // tiles_per_plane
        p_tile = tile_id % tiles_per_plane
        c = plane_id % num_channels
        bf = plane_id // num_channels
        f = bf % num_frames
        b = bf // num_frames
        p_offs = p_tile * BLOCK_P + p_base
        p_mask = p_offs < plane_pixels
        in_base = ((b * num_channels + c) * num_frames + f) * plane_pixels
        out_base = ((b * num_frames + f) * num_channels + c) * plane_pixels
        val = tl.load(src_ptr + in_base + p_offs, mask=p_mask, other=0.0).to(tl.float32)
        val = val * 0.5 + 0.5
        val = tl.minimum(tl.maximum(val, 0.0), 1.0) * 255.0
        tl.store(dst_ptr + out_base + p_offs, val.to(tl.uint8), mask=p_mask)


def triton_video_bcfhw_to_bfchw_rgb8(video: torch.Tensor) -> torch.Tensor | None:
    """Convert contiguous NPU ``[B, C, F, H, W]`` float video in ``[-1, 1]`` to
    contiguous ``[B, F, C, H, W]`` ``uint8`` RGB8 in one VectorCore launch.

    Returns ``None`` on unsupported inputs so callers fall back to PyTorch.
    """
    if (
        video.device.type != "npu"
        or video.ndim != 5
        or not video.is_contiguous()
        or video.dtype not in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return None
    batch, channels, frames, height, width = (int(dim) for dim in video.shape)
    plane_pixels = height * width
    total_planes = batch * frames * channels
    if total_planes <= 0 or plane_pixels <= 0:
        return None

    tiles = total_planes * ((plane_pixels + _BLOCK_PIXELS - 1) // _BLOCK_PIXELS)
    num_progs = min(_NUM_VECTOR_CORES, tiles)
    output = torch.empty((batch, frames, channels, height, width), dtype=torch.uint8, device=video.device)
    _video_bcfhw_to_bfchw_rgb8_kernel[(num_progs,)](
        video,
        output,
        channels,
        frames,
        plane_pixels,
        total_planes,
        BLOCK_P=_BLOCK_PIXELS,
        NUM_PROGS=num_progs,
    )
    return output
