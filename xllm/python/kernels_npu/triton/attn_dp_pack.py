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

"""Fused Ascend Triton packing kernels for C3 attention-DP all-to-all."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_LATENT_EAGER_MIN_BYTES = 16 * 1024 * 1024


def _in_npu_graph_capture() -> bool:
    npu_mod = getattr(torch, "npu", None)
    is_capturing = getattr(npu_mod, "is_current_stream_capturing", None)
    if callable(is_capturing):
        try:
            return bool(is_capturing())
        except RuntimeError:
            return False
    return False


@triton.jit
def _pack_quantized_value_dp_tp_kernel(
    val_ptr,
    scale_ptr,
    out_ptr,
    dp_size,
    local_tokens,
    padded_tokens,
    shard_words,
    row_words,
    BLOCK_W: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    total_rows = dp_size * padded_tokens
    payload_words = shard_words + 1
    w_base = tl.arange(0, BLOCK_W)
    for row_idx in range(pid, total_rows, NUM_PROGS):
        shard = row_idx // padded_tokens
        tok = row_idx % padded_tokens
        out_row = row_idx * payload_words
        is_valid = tok < local_tokens
        src_tok = tl.where(is_valid, tok, 0)
        src_row = src_tok * row_words + shard * shard_words
        w_start = 0
        while w_start < shard_words:
            w_offs = w_start + w_base
            w_mask = w_offs < shard_words
            vals = tl.load(val_ptr + src_row + w_offs, mask=w_mask & is_valid, other=0)
            tl.store(out_ptr + out_row + w_offs, vals, mask=w_mask)
            w_start += BLOCK_W
        scale_bits = tl.load(scale_ptr + src_tok, mask=is_valid, other=0x3F800000)
        tl.store(out_ptr + out_row + shard_words, scale_bits)


@triton.jit
def _pack_attention_latent_dp_tp_kernel(
    src_ptr,
    dst_ptr,
    dp_size,
    local_tokens,
    padded_tokens,
    shard_words,
    row_words,
    BLOCK_W: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    total_rows = dp_size * padded_tokens
    w_base = tl.arange(0, BLOCK_W)
    for row_idx in range(pid, total_rows, NUM_PROGS):
        shard = row_idx // padded_tokens
        tok = row_idx % padded_tokens
        dst_row = row_idx * shard_words
        is_valid = tok < local_tokens
        src_tok = tl.where(is_valid, tok, 0)
        src_row = src_tok * row_words + shard * shard_words
        w_start = 0
        while w_start < shard_words:
            w_offs = w_start + w_base
            w_mask = w_offs < shard_words
            vals = tl.load(src_ptr + src_row + w_offs, mask=w_mask & is_valid, other=0)
            tl.store(dst_ptr + dst_row + w_offs, vals, mask=w_mask)
            w_start += BLOCK_W


def triton_pack_quantized_value_dp_tp(
    quantized_value_by_owner: torch.Tensor,
    pertoken_scale: torch.Tensor,
    dp_size: int,
    padded_tokens: int,
    shard_features: int,
) -> torch.Tensor | None:
    """Fuse zero-padding, shard transpose, and FP32-scale byte packing for C3 INT8 V.

    Returns ``None`` on unsupported inputs so callers fall back to PyTorch.
    """
    if (
        quantized_value_by_owner.device.type != "npu"
        or dp_size < 2
        or shard_features <= 0
        or shard_features % 4 != 0
        or not quantized_value_by_owner.is_contiguous()
        or quantized_value_by_owner.dtype != torch.int8
        or pertoken_scale.dtype != torch.float32
        or pertoken_scale.device != quantized_value_by_owner.device
    ):
        return None
    local_tokens = int(quantized_value_by_owner.shape[0])
    total_rows = dp_size * padded_tokens
    if local_tokens <= 0 or padded_tokens < local_tokens or total_rows <= 0:
        return None

    scale_contig = pertoken_scale.reshape(local_tokens).contiguous()
    shard_words = shard_features // 4
    row_words = dp_size * shard_words
    block_w = min(2048, max(256, 1 << (shard_words - 1).bit_length()))
    num_progs = min(_NUM_VECTOR_CORES, total_rows)

    packed_i32 = torch.empty(
        (total_rows, shard_words + 1),
        dtype=torch.int32,
        device=quantized_value_by_owner.device,
    )
    _pack_quantized_value_dp_tp_kernel[(num_progs,)](
        quantized_value_by_owner.view(torch.int32),
        scale_contig.view(torch.int32),
        packed_i32,
        dp_size,
        local_tokens,
        padded_tokens,
        shard_words,
        row_words,
        BLOCK_W=block_w,
        NUM_PROGS=num_progs,
    )
    return packed_i32.view(torch.uint8)


def triton_pack_attention_latent_dp_tp(
    attention_by_owner: torch.Tensor,
    dp_size: int,
    padded_tokens: int,
    local_heads: int,
    kv_lora_rank: int,
) -> torch.Tensor | None:
    """Fuse zero-padding and DP-shard permute for C3 attention latent all-to-all.

    Gated to NPUGraph capture/replay or large Eager payloads so small Eager
    calls incur zero Triton host-dispatch regressions.
    """
    if (
        attention_by_owner.device.type != "npu"
        or dp_size < 2
        or not attention_by_owner.is_contiguous()
        or attention_by_owner.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return None
    local_tokens = int(attention_by_owner.shape[0])
    total_rows = dp_size * padded_tokens
    shard_bytes = local_heads * kv_lora_rank * attention_by_owner.element_size()
    if local_tokens <= 0 or padded_tokens < local_tokens or shard_bytes <= 0 or shard_bytes % 4 != 0:
        return None
    if not _in_npu_graph_capture() and total_rows * shard_bytes < _LATENT_EAGER_MIN_BYTES:
        return None

    shard_words = shard_bytes // 4
    row_words = dp_size * shard_words
    block_w = min(2048, max(256, 1 << (shard_words - 1).bit_length()))
    num_progs = min(_NUM_VECTOR_CORES, total_rows)

    packed = torch.empty(
        (total_rows, local_heads, kv_lora_rank),
        dtype=attention_by_owner.dtype,
        device=attention_by_owner.device,
    )
    _pack_attention_latent_dp_tp_kernel[(num_progs,)](
        attention_by_owner.view(torch.int32),
        packed.view(torch.int32),
        dp_size,
        local_tokens,
        padded_tokens,
        shard_words,
        row_words,
        BLOCK_W=block_w,
        NUM_PROGS=num_progs,
    )
    return packed
