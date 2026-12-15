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
# ==============================================================================
"""Fused single-pass Ascend Triton multimodal embedding and deepstack scatter."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_BLOCK_DIM = 2048


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_embeds",
        "embeds_stride",
        "in_stride",
        "ds_stride",
    ]
)
def _scatter_multimodal_kernel(
    inputs_embeds_ptr,
    deepstack_acc_ptr,
    embeds_ptr,
    mask_u8_ptr,
    cumsum_i32_ptr,
    num_tokens,
    num_embeds,
    embeds_stride,
    in_stride,
    ds_stride,
    VISUAL_DIM: tl.constexpr,
    MS_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    d_lanes = tl.arange(0, BLOCK_D)
    token = pid
    while token < num_tokens:
        if tl.load(mask_u8_ptr + token) != 0:
            src_row = (tl.load(cumsum_i32_ptr + token) - 1).to(tl.int64)
            if src_row >= 0 and src_row < num_embeds:
                src_base = src_row * embeds_stride
                dst_in = token.to(tl.int64) * in_stride
                for offset in range(0, VISUAL_DIM, BLOCK_D):
                    col = offset + d_lanes
                    valid = col < VISUAL_DIM
                    val = tl.load(embeds_ptr + src_base + col, valid, other=0)
                    tl.store(inputs_embeds_ptr + dst_in + col, val, valid)
                if MS_DIM > 0:
                    dst_ds = token.to(tl.int64) * ds_stride
                    for offset in range(0, MS_DIM, BLOCK_D):
                        col = offset + d_lanes
                        valid = col < MS_DIM
                        val = tl.load(embeds_ptr + src_base + VISUAL_DIM + col, valid, other=0)
                        tl.store(deepstack_acc_ptr + dst_ds + col, val, valid)
        token += num_progs


def fused_scatter_multimodal(
    inputs_embeds: torch.Tensor,
    deepstack_acc: torch.Tensor | None,
    embeds: torch.Tensor,
    mask: torch.Tensor,
    visual_dim: int,
    num_level: int,
) -> bool:
    """Scatter packed multimodal embeddings and deepstack features in one pass.

    Uses device-side cumsum instead of mask.nonzero() to avoid D2H
    synchronizations and reads embeds directly without torch.split copies.
    Returns True when the fused kernel ran, or False to fall back.
    """
    if (
        inputs_embeds.device.type != "npu"
        or embeds.device != inputs_embeds.device
        or mask.device != inputs_embeds.device
        or embeds.ndim != 2
        or inputs_embeds.ndim != 2
        or embeds.stride(-1) != 1
        or inputs_embeds.stride(-1) != 1
        or mask.dtype != torch.bool
        or mask.numel() != inputs_embeds.shape[0]
        or visual_dim <= 0
        or num_level < 0
        or inputs_embeds.shape[1] != visual_dim
        or embeds.shape[1] != visual_dim * (1 + num_level)
    ):
        return False
    if num_level > 0:
        if (
            deepstack_acc is None
            or deepstack_acc.device != inputs_embeds.device
            or deepstack_acc.ndim != 2
            or deepstack_acc.stride(-1) != 1
            or deepstack_acc.shape != (inputs_embeds.shape[0], visual_dim * num_level)
            or deepstack_acc.dtype != inputs_embeds.dtype
        ):
            return False
    num_tokens = inputs_embeds.shape[0]
    num_embeds = embeds.shape[0]
    if num_tokens == 0 or num_embeds == 0:
        return True
    src = embeds if embeds.dtype == inputs_embeds.dtype else embeds.to(inputs_embeds.dtype)
    mask_u8 = mask.reshape(-1).contiguous().view(torch.uint8)
    cumsum_i32 = mask_u8.to(torch.int32).cumsum(0)
    ds_ptr = deepstack_acc if num_level > 0 and deepstack_acc is not None else inputs_embeds
    _scatter_multimodal_kernel[(min(_NUM_VECTOR_CORES, num_tokens),)](
        inputs_embeds,
        ds_ptr,
        src,
        mask_u8,
        cumsum_i32,
        num_tokens,
        num_embeds,
        src.stride(0),
        inputs_embeds.stride(0),
        ds_ptr.stride(0),
        VISUAL_DIM=visual_dim,
        MS_DIM=visual_dim * num_level,
        BLOCK_D=_BLOCK_DIM,
    )
    return True
