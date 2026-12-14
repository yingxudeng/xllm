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

"""Fused Ascend Triton channel-first RMSNorm for Wan2.1 VAE."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MIN_SPATIAL_ELEMENTS = 49152
_LARGE_SPATIAL_THRESHOLD = 524288


@triton.jit
def _wan_vae_rmsnorm_cf_kernel(
    x_ptr,
    gamma_ptr,
    bias_ptr,
    out_ptr,
    scale,
    num_batches,
    channels,
    spatial,
    HAS_BIAS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_per_batch = tl.cdiv(spatial, BLOCK_S)
    total_tiles = num_batches * tiles_per_batch
    for tile_id in range(pid, total_tiles, NUM_PROGS):
        batch_idx = tile_id // tiles_per_batch
        s_tile = tile_id % tiles_per_batch
        s_offs = s_tile * BLOCK_S + tl.arange(0, BLOCK_S)
        s_mask = s_offs < spatial
        base = batch_idx * channels * spatial

        sum_sq = tl.zeros((BLOCK_S,), dtype=tl.float32)
        for c in range(0, channels):
            val = tl.load(x_ptr + base + c * spatial + s_offs, mask=s_mask, other=0.0).to(tl.float32)
            sum_sq += val * val
        inv_norm = 1.0 / tl.maximum(tl.sqrt(sum_sq), 1e-12)

        for c in range(0, channels):
            val = tl.load(x_ptr + base + c * spatial + s_offs, mask=s_mask, other=0.0).to(tl.float32)
            gamma = tl.load(gamma_ptr + c).to(tl.float32)
            out = ((val * inv_norm) * scale) * gamma
            if HAS_BIAS:
                bias = tl.load(bias_ptr + c).to(tl.float32)
                out = out + bias
            tl.store(out_ptr + base + c * spatial + s_offs, out, mask=s_mask)


def triton_wan_vae_rmsnorm_channel_first(
    x: torch.Tensor,
    scale: float,
    gamma: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run fused channel-first WanRMS_norm on Ascend NPU when profitable.

    Returns ``None`` so the caller falls back to PyTorch when inputs do not
    qualify (CPU, non-contiguous, small spatial plane, or unsupported dtype).
    """
    if (
        x.device.type != "npu"
        or x.ndim < 3
        or not x.is_contiguous()
        or x.dtype not in (torch.float32, torch.bfloat16)
        or gamma.device != x.device
    ):
        return None

    num_batches = int(x.shape[0])
    channels = int(x.shape[1])
    spatial = int(x.numel() // (num_batches * channels)) if num_batches > 0 and channels > 0 else 0
    if num_batches <= 0 or channels <= 0 or spatial < _MIN_SPATIAL_ELEMENTS:
        return None
    if gamma.numel() != channels:
        return None

    has_bias = isinstance(bias, torch.Tensor)
    if has_bias:
        if bias.device != x.device or bias.numel() != channels:
            return None
        bias_flat = bias.reshape(channels).contiguous()
    else:
        bias_flat = gamma.reshape(channels).contiguous()
    gamma_flat = gamma.reshape(channels).contiguous()

    block_s = 4096 if spatial >= _LARGE_SPATIAL_THRESHOLD else 2048
    tiles = num_batches * ((spatial + block_s - 1) // block_s)
    num_progs = min(_NUM_VECTOR_CORES, tiles)

    out = torch.empty_like(x)
    _wan_vae_rmsnorm_cf_kernel[(num_progs,)](
        x,
        gamma_flat,
        bias_flat,
        out,
        float(scale),
        num_batches,
        channels,
        spatial,
        HAS_BIAS=has_bias,
        BLOCK_S=block_s,
        NUM_PROGS=num_progs,
    )
    return out
