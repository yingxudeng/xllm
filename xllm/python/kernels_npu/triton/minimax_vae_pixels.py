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

"""Fused Ascend Triton pixel postprocess/preprocess kernels for MiniMax-H3 VAE."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MIN_PIXELS = 4096


@triton.jit
def _decode_fchw_kernel(
    in_ptr,
    out_ptr,
    batch_size,
    num_frames,
    hw,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    fhw = num_frames * hw
    sample_stride = 3 * fhw
    blocks_per_frame = tl.cdiv(hw, BLOCK_P)
    total_blocks = batch_size * num_frames * blocks_per_frame
    blk = pid
    while blk < total_blocks:
        bf = blk // blocks_per_frame
        p_blk = blk - bf * blocks_per_frame
        b_idx = bf // num_frames
        f_idx = bf - b_idx * num_frames
        p_offs = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < hw
        in_base = b_idx * sample_stride + f_idx * hw + p_offs
        out_base = b_idx * sample_stride + f_idx * (3 * hw) + p_offs
        r = tl.load(in_ptr + in_base, mask=p_mask, other=0.0)
        g = tl.load(in_ptr + in_base + fhw, mask=p_mask, other=0.0)
        b = tl.load(in_ptr + in_base + 2 * fhw, mask=p_mask, other=0.0)
        r = tl.minimum(tl.maximum(r.to(tl.float32) * 0.229 + 0.485, 0.0), 1.0).to(r.dtype)
        g = tl.minimum(tl.maximum(g.to(tl.float32) * 0.224 + 0.456, 0.0), 1.0).to(g.dtype)
        b = tl.minimum(tl.maximum(b.to(tl.float32) * 0.225 + 0.406, 0.0), 1.0).to(b.dtype)
        tl.store(out_ptr + out_base, r, mask=p_mask)
        tl.store(out_ptr + out_base + hw, g, mask=p_mask)
        tl.store(out_ptr + out_base + 2 * hw, b, mask=p_mask)
        blk += num_progs


@triton.jit
def _decode_rgb8_planar_kernel(
    in_ptr,
    out_ptr,
    batch_size,
    num_frames,
    hw,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    fhw = num_frames * hw
    sample_stride = 3 * fhw
    blocks_per_frame = tl.cdiv(hw, BLOCK_P)
    total_blocks = batch_size * num_frames * blocks_per_frame
    blk = pid
    while blk < total_blocks:
        bf = blk // blocks_per_frame
        p_blk = blk - bf * blocks_per_frame
        b_idx = bf // num_frames
        f_idx = bf - b_idx * num_frames
        p_offs = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < hw
        in_base = b_idx * sample_stride + f_idx * hw + p_offs
        out_base = b_idx * sample_stride + f_idx * (3 * hw) + p_offs
        r = tl.load(in_ptr + in_base, mask=p_mask, other=0.0).to(tl.float32)
        g = tl.load(in_ptr + in_base + fhw, mask=p_mask, other=0.0).to(tl.float32)
        b = tl.load(in_ptr + in_base + 2 * fhw, mask=p_mask, other=0.0).to(tl.float32)
        r_u8 = (tl.minimum(tl.maximum(r * 0.229 + 0.485, 0.0), 1.0) * 255.0).to(tl.uint8)
        g_u8 = (tl.minimum(tl.maximum(g * 0.224 + 0.456, 0.0), 1.0) * 255.0).to(tl.uint8)
        b_u8 = (tl.minimum(tl.maximum(b * 0.225 + 0.406, 0.0), 1.0) * 255.0).to(tl.uint8)
        tl.store(out_ptr + out_base, r_u8, mask=p_mask)
        tl.store(out_ptr + out_base + hw, g_u8, mask=p_mask)
        tl.store(out_ptr + out_base + 2 * hw, b_u8, mask=p_mask)
        blk += num_progs


@triton.jit
def _encode_normalize_kernel(
    in_ptr,
    out_ptr,
    batch_size,
    num_frames,
    hw,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    fhw = num_frames * hw
    sample_stride = 3 * fhw
    blocks_per_frame = tl.cdiv(hw, BLOCK_P)
    total_blocks = batch_size * num_frames * blocks_per_frame
    inv_255 = 1.0 / 255.0
    inv_sr = 1.0 / 0.229
    inv_sg = 1.0 / 0.224
    inv_sb = 1.0 / 0.225
    blk = pid
    while blk < total_blocks:
        bf = blk // blocks_per_frame
        p_blk = blk - bf * blocks_per_frame
        b_idx = bf // num_frames
        f_idx = bf - b_idx * num_frames
        p_offs = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < hw
        base = b_idx * sample_stride + f_idx * hw + p_offs
        r = tl.load(in_ptr + base, mask=p_mask, other=0).to(tl.float32)
        g = tl.load(in_ptr + base + fhw, mask=p_mask, other=0).to(tl.float32)
        b = tl.load(in_ptr + base + 2 * fhw, mask=p_mask, other=0).to(tl.float32)
        tl.store(out_ptr + base, (r * inv_255 - 0.485) * inv_sr, mask=p_mask)
        tl.store(out_ptr + base + fhw, (g * inv_255 - 0.456) * inv_sg, mask=p_mask)
        tl.store(out_ptr + base + 2 * fhw, (b * inv_255 - 0.406) * inv_sb, mask=p_mask)
        blk += num_progs


def triton_minimax_vae_decode_pixels(
    decoded: torch.Tensor,
    *,
    packed_rgb24: bool = False,
) -> torch.Tensor | None:
    """Fuse ImageNet denormalize, clamp, optional uint8 quantize, and layout transpose."""
    if (
        decoded.device.type != "npu"
        or decoded.ndim != 5
        or decoded.shape[1] != 3
        or not decoded.is_contiguous()
        or decoded.dtype not in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return None
    batch, _, frames, height, width = decoded.shape
    hw = height * width
    if batch * frames * hw < _MIN_PIXELS:
        return None
    block_p = 2048
    total_blocks = batch * frames * triton.cdiv(hw, block_p)
    grid = (min(_NUM_VECTOR_CORES, total_blocks),)
    if packed_rgb24:
        planar = torch.empty((batch, frames, 3, height, width), dtype=torch.uint8, device=decoded.device)
        _decode_rgb8_planar_kernel[grid](decoded, planar, batch, frames, hw, BLOCK_P=block_p)
        return planar.permute(0, 1, 3, 4, 2).contiguous()
    out = torch.empty((batch, frames, 3, height, width), dtype=decoded.dtype, device=decoded.device)
    _decode_fchw_kernel[grid](decoded, out, batch, frames, hw, BLOCK_P=block_p)
    return out


def triton_minimax_vae_encode_normalize(pixels: torch.Tensor) -> torch.Tensor | None:
    """Fuse uint8/float -> fp32 / 255 ImageNet normalization for reference video encoding."""
    if (
        pixels.device.type != "npu"
        or pixels.ndim != 5
        or pixels.shape[1] != 3
        or not pixels.is_contiguous()
        or pixels.dtype not in (torch.uint8, torch.float32, torch.float16, torch.bfloat16)
    ):
        return None
    batch, _, frames, height, width = pixels.shape
    hw = height * width
    if batch * frames * hw < _MIN_PIXELS:
        return None
    out = torch.empty(pixels.shape, dtype=torch.float32, device=pixels.device)
    block_p = 2048
    total_blocks = batch * frames * triton.cdiv(hw, block_p)
    grid = (min(_NUM_VECTOR_CORES, total_blocks),)
    _encode_normalize_kernel[grid](pixels, out, batch, frames, hw, BLOCK_P=block_p)
    return out
