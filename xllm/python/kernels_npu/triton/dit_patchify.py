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

"""Fused Ascend Triton 2x2 spatial video latent patchify/unpatchify kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MAX_CHANNELS = 64
# Gate to real video latent volumes where int32-packed 2x2 transpose wins cleanly.
_MIN_ELEMENTS = 1_500_000


@triton.jit
def _patchify_2x2_i32_kernel(
    in_i32_ptr,
    out_i32_ptr,
    channels,
    frames,
    height,
    wp_size,
    hp_size,
    BLOCK_C: tl.constexpr,
    BLOCK_WP: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    wp_tiles = tl.cdiv(wp_size, BLOCK_WP)
    total_tiles = frames * hp_size * wp_tiles
    fh_stride = height * wp_size
    c_stride = frames * fh_stride
    tile = pid
    while tile < total_tiles:
        fhp = tile // wp_tiles
        wpt = tile - fhp * wp_tiles
        f = fhp // hp_size
        hp = fhp - f * hp_size
        wp0 = wpt * BLOCK_WP
        c_offs = tl.arange(0, BLOCK_C)[:, None]
        wp_offs = (wp0 + tl.arange(0, BLOCK_WP))[None, :]
        in_mask = (c_offs < channels) & (wp_offs < wp_size)
        base0 = c_offs * c_stride + f * fh_stride + (2 * hp) * wp_size + wp_offs
        r0 = tl.load(in_i32_ptr + base0, mask=in_mask, other=0)
        r1 = tl.load(in_i32_ptr + base0 + wp_size, mask=in_mask, other=0)
        r0_t = tl.reshape(tl.trans(r0), (BLOCK_WP * BLOCK_C,))
        r1_t = tl.reshape(tl.trans(r1), (BLOCK_WP * BLOCK_C,))
        packed = tl.reshape(tl.join(r0_t, r1_t), (BLOCK_WP, 2 * BLOCK_C))
        out_rows = (f * hp_size + hp) * wp_size + wp0 + tl.arange(0, BLOCK_WP)[:, None]
        out_cols = tl.arange(0, 2 * BLOCK_C)[None, :]
        out_mask = ((wp0 + tl.arange(0, BLOCK_WP)[:, None]) < wp_size) & (out_cols < (2 * channels))
        tl.store(out_i32_ptr + out_rows * (2 * channels) + out_cols, packed, mask=out_mask)
        tile += num_progs


@triton.jit
def _unpatchify_2x2_i32_kernel(
    in_i32_ptr,
    out_i32_ptr,
    channels,
    frames,
    height,
    wp_size,
    hp_size,
    BLOCK_C: tl.constexpr,
    BLOCK_WP: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    wp_tiles = tl.cdiv(wp_size, BLOCK_WP)
    total_tiles = frames * hp_size * wp_tiles
    fh_stride = height * wp_size
    c_stride = frames * fh_stride
    tile = pid
    while tile < total_tiles:
        fhp = tile // wp_tiles
        wpt = tile - fhp * wp_tiles
        f = fhp // hp_size
        hp = fhp - f * hp_size
        wp0 = wpt * BLOCK_WP
        in_rows = (f * hp_size + hp) * wp_size + wp0 + tl.arange(0, BLOCK_WP)[:, None]
        in_cols = tl.arange(0, 2 * BLOCK_C)[None, :]
        in_mask = ((wp0 + tl.arange(0, BLOCK_WP)[:, None]) < wp_size) & (in_cols < (2 * channels))
        packed = tl.load(in_i32_ptr + in_rows * (2 * channels) + in_cols, mask=in_mask, other=0)
        r0_flat, r1_flat = tl.split(tl.reshape(packed, (BLOCK_WP * BLOCK_C, 2)))
        r0 = tl.trans(tl.reshape(r0_flat, (BLOCK_WP, BLOCK_C)))
        r1 = tl.trans(tl.reshape(r1_flat, (BLOCK_WP, BLOCK_C)))
        c_offs = tl.arange(0, BLOCK_C)[:, None]
        wp_offs = (wp0 + tl.arange(0, BLOCK_WP))[None, :]
        out_mask = (c_offs < channels) & (wp_offs < wp_size)
        base0 = c_offs * c_stride + f * fh_stride + (2 * hp) * wp_size + wp_offs
        tl.store(out_i32_ptr + base0, r0, mask=out_mask)
        tl.store(out_i32_ptr + base0 + wp_size, r1, mask=out_mask)
        tile += num_progs


def triton_patchify_2x2(
    latent: torch.Tensor,
    frames: int,
    height: int,
    width: int,
    patch_height: int,
    patch_width: int,
) -> torch.Tensor | None:
    """Fuse 7D [1, C, F, H//2, 2, W//2, 2] -> [1, F*(H//2)*(W//2), C*4] on NPU."""
    if (
        latent.device.type != "npu"
        or latent.dtype not in (torch.bfloat16, torch.float16)
        or not latent.is_contiguous()
        or patch_height != 2
        or patch_width != 2
        or latent.ndim != 5
        or latent.shape[0] != 1
        or latent.shape[2] != frames
        or latent.shape[3] != height
        or latent.shape[4] != width
        or height % 2 != 0
        or width % 2 != 0
    ):
        return None
    channels = latent.shape[1]
    if channels <= 0 or channels > _MAX_CHANNELS or latent.numel() < _MIN_ELEMENTS:
        return None
    hp_size = height // 2
    wp_size = width // 2
    block_c = triton.next_power_of_2(channels)
    block_wp = 32 if wp_size >= 32 else 16
    out = torch.empty((1, frames * hp_size * wp_size, channels * 4), dtype=latent.dtype, device=latent.device)
    grid = (min(_NUM_VECTOR_CORES, frames * hp_size * triton.cdiv(wp_size, block_wp)),)
    _patchify_2x2_i32_kernel[grid](
        latent.view(-1).view(torch.int32),
        out.view(-1).view(torch.int32),
        channels,
        frames,
        height,
        wp_size,
        hp_size,
        BLOCK_C=block_c,
        BLOCK_WP=block_wp,
    )
    return out


def triton_unpatchify_2x2(
    rows: torch.Tensor,
    frames: int,
    height: int,
    width: int,
    patch_height: int,
    patch_width: int,
) -> torch.Tensor | None:
    """Fuse 7D [1, F*(H//2)*(W//2), C*4] -> [1, C, F, H, W] on NPU."""
    if (
        rows.device.type != "npu"
        or rows.dtype not in (torch.bfloat16, torch.float16)
        or not rows.is_contiguous()
        or patch_height != 2
        or patch_width != 2
        or rows.ndim != 3
        or rows.shape[0] != 1
        or height % 2 != 0
        or width % 2 != 0
        or rows.shape[2] % 4 != 0
    ):
        return None
    hp_size = height // 2
    wp_size = width // 2
    channels = rows.shape[2] // 4
    if (
        rows.shape[1] != frames * hp_size * wp_size
        or channels <= 0
        or channels > _MAX_CHANNELS
        or rows.numel() < _MIN_ELEMENTS
    ):
        return None
    block_c = triton.next_power_of_2(channels)
    block_wp = 32 if wp_size >= 32 else 16
    out = torch.empty((1, channels, frames, height, width), dtype=rows.dtype, device=rows.device)
    grid = (min(_NUM_VECTOR_CORES, frames * hp_size * triton.cdiv(wp_size, block_wp)),)
    _unpatchify_2x2_i32_kernel[grid](
        rows.view(-1).view(torch.int32),
        out.view(-1).view(torch.int32),
        channels,
        frames,
        height,
        wp_size,
        hp_size,
        BLOCK_C=block_c,
        BLOCK_WP=block_wp,
    )
    return out
