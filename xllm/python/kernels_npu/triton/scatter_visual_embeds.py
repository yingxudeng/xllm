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
"""Fused Ascend Triton visual-embedding scatter for VLM prefill.

Eliminates ``aclnnNonzeroV2`` / boolean-mask host syncs and intermediate
``embeds.to(dtype)`` copies when merging visual features into token embeddings
in ``Qwen3_5ForConditionalGeneration`` and ``DeepseekOCRForCausalLM``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NPU_NUM_VECTOR_CORES = 48
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# When validate_count=True requires a host count check, only larger visual
# payloads amortize the cumsum+sync vs aclnnNonzeroV2; smaller ones fall back
# for zero regression.
_VALIDATE_COUNT_MIN_ELEMS = 2_500_000


@triton.jit(do_not_specialize=["num_tokens", "hidden_size", "num_embeds", "embed_row_stride"])
def _scatter_visual_embeds_kernel(
    inputs_ptr,
    embeds_ptr,
    mask_ptr,
    pos_ptr,
    num_tokens,
    hidden_size,
    num_embeds,
    embed_row_stride,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    d_offs = tl.arange(0, BLOCK_D)
    h64 = hidden_size.to(tl.int64)
    es64 = embed_row_stride.to(tl.int64)

    tok = pid
    while tok < num_tokens:
        is_mm = tl.load(mask_ptr + tok)
        if is_mm != 0:
            src_row = tl.load(pos_ptr + tok) - 1
            if src_row >= 0 and src_row < num_embeds:
                dst_base = tok.to(tl.int64) * h64
                src_base = src_row.to(tl.int64) * es64
                off = 0
                while off < hidden_size:
                    col = off + d_offs
                    valid = col < hidden_size
                    val = tl.load(embeds_ptr + src_base + col, mask=valid, other=0.0)
                    tl.store(inputs_ptr + dst_base + col, val, mask=valid)
                    off += BLOCK_D
        tok += nprogs


def triton_scatter_visual_embeds(
    inputs_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    token_id: int,
    embeds: torch.Tensor,
    *,
    validate_count: bool = False,
    force: bool = False,
) -> bool:
    """Scatter visual rows matching ``input_ids == token_id`` into ``inputs_embeds`` in-place.

    Returns ``True`` when the fused NPU Triton path handled the scatter, or
    ``False`` when the inputs are ineligible so the caller falls back to PyTorch.
    When ``validate_count=True``, raises ``ValueError`` if the matched token
    count or hidden width disagrees with ``embeds.shape`` (matching Qwen3.5-VL).
    """
    device = inputs_embeds.device
    if (
        device.type != "npu"
        or input_ids.device != device
        or embeds.device != device
        or inputs_embeds.ndim != 2
        or input_ids.ndim != 1
        or inputs_embeds.shape[0] != input_ids.shape[0]
        or not inputs_embeds.is_contiguous()
        or inputs_embeds.dtype not in _SUPPORTED_DTYPES
        or embeds.dtype not in _SUPPORTED_DTYPES
    ):
        return False

    if validate_count and not force and embeds.numel() < _VALIDATE_COUNT_MIN_ELEMS:
        return False

    num_tokens, hidden_size = inputs_embeds.shape
    if num_tokens == 0:
        if validate_count and tuple(embeds.shape) != (0, hidden_size):
            raise ValueError(f"visual embedding shape {tuple(embeds.shape)} does not match {(0, hidden_size)}")
        return True

    mask_u8 = (input_ids == token_id).view(torch.uint8)
    pos = mask_u8.to(torch.int32).cumsum(0)
    if validate_count:
        matched = int(pos[-1].item())
        expected_shape = (matched, hidden_size)
        if tuple(embeds.shape) != expected_shape:
            raise ValueError(f"visual embedding shape {tuple(embeds.shape)} does not match {expected_shape}")
        if matched == 0:
            return True
    elif embeds.ndim != 2 or embeds.shape[1] != hidden_size:
        return False
    elif embeds.shape[0] == 0:
        return True

    embeds_view = embeds if embeds.stride(-1) == 1 else embeds.contiguous()
    block_d = 2048 if hidden_size >= 2048 else 1024
    grid = (min(_NPU_NUM_VECTOR_CORES, num_tokens),)
    _scatter_visual_embeds_kernel[grid](
        inputs_embeds,
        embeds_view,
        mask_u8,
        pos,
        num_tokens,
        hidden_size,
        embeds_view.shape[0],
        embeds_view.stride(0),
        BLOCK_D=block_d,
    )
    return True
