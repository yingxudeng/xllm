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

"""Fused Ascend Triton C8 MLA KV-cache quantize + pack + scatter kernel."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_TILE_SIZE = 128
# Measured crossover on Ascend 910 A3: T<=1024 wins in both Eager (1.24-1.29x)
# and ACLGraph (1.81-3.75x); large prefills keep the native block-quant path.
_MAX_FUSED_TOKENS = 1024


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@triton.jit
def _mla_c8_quant_pack_scatter_kernel(
    latent_ptr,
    rope_i32_ptr,
    slots_ptr,
    cache_i8_ptr,
    cache_i32_ptr,
    num_tokens,
    kv_lora: tl.constexpr,
    num_tiles: tl.constexpr,
    rope_i32: tl.constexpr,
    row_bytes: tl.constexpr,
    row_i32: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    tile_idx = tl.arange(0, num_tiles)[:, None]
    elem_idx = tl.arange(0, 128)[None, :]
    tile_flat = tile_idx * 128 + elem_idx
    rope_offs = tl.arange(0, rope_i32)
    scale_offs = tl.arange(0, num_tiles)
    t = pid
    while t < num_tokens:
        slot = tl.load(slots_ptr + t).to(tl.int64)
        if slot >= 0:
            x = tl.load(latent_ptr + t * kv_lora + tile_flat).to(tl.float32)
            amax = tl.max(tl.abs(x), axis=1)
            scale = amax / 127.0
            inv_scale = tl.where(amax > 0.0, 127.0 / amax, 0.0)
            y = x * inv_scale[:, None]
            q = tl.where(y >= 0.0, tl.floor(y + 0.5), tl.ceil(y - 0.5))
            q = tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8)
            dst_i8 = cache_i8_ptr + slot * row_bytes
            dst_i32 = cache_i32_ptr + slot * row_i32
            tl.store(dst_i8 + tile_flat, q)
            rv = tl.load(rope_i32_ptr + t * rope_i32 + rope_offs)
            tl.store(dst_i32 + (kv_lora // 4) + rope_offs, rv)
            tl.store(
                dst_i32 + (kv_lora // 4) + rope_i32 + scale_offs,
                scale.to(tl.int32, bitcast=True),
            )
        t += num_progs


def triton_write_mla_c8_kv_cache(
    slot_mapping: torch.Tensor,
    key_latent: torch.Tensor,
    key_rope: torch.Tensor,
    packed_cache: torch.Tensor,
) -> bool:
    """Quantize key_latent (1x128 symmetric int8), pack bf16 rope + fp32 scales, and scatter.

    Returns True when the fused NPU Triton path executed, False to fall back to
    the standard dynamic_block_quant + cat + scatter_nd_update path.
    """
    if (
        packed_cache.device.type != "npu"
        or key_latent.device != packed_cache.device
        or key_rope.device != packed_cache.device
        or slot_mapping.device != packed_cache.device
    ):
        return False
    if (
        packed_cache.dtype != torch.int8
        or key_rope.dtype != torch.bfloat16
        or key_latent.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or slot_mapping.dtype not in (torch.int32, torch.int64)
    ):
        return False
    num_tokens = key_latent.size(0)
    if num_tokens == 0:
        return True
    if num_tokens > _MAX_FUSED_TOKENS:
        return False
    kv_lora = key_latent.size(-1)
    rope_dim = key_rope.size(-1)
    cache_head_dim = packed_cache.size(-1)
    if kv_lora % _TILE_SIZE != 0 or rope_dim % 2 != 0 or cache_head_dim % 4 != 0:
        return False
    num_tiles = kv_lora // _TILE_SIZE
    rope_i32 = rope_dim // 2
    expected = kv_lora + 2 * rope_dim + 4 * num_tiles
    if cache_head_dim != expected or not _is_power_of_two(num_tiles) or not _is_power_of_two(rope_i32):
        return False
    if key_latent.numel() != num_tokens * kv_lora or key_rope.numel() != num_tokens * rope_dim:
        return False
    if slot_mapping.numel() != num_tokens:
        return False
    if not (
        key_latent.is_contiguous()
        and key_rope.is_contiguous()
        and slot_mapping.is_contiguous()
        and packed_cache.is_contiguous()
    ):
        return False

    cache_2d = packed_cache.view(-1, cache_head_dim)
    grid = (min(_NUM_VECTOR_CORES, num_tokens),)
    _mla_c8_quant_pack_scatter_kernel[grid](
        key_latent.view(num_tokens, kv_lora),
        key_rope.view(num_tokens, rope_dim).view(torch.int32),
        slot_mapping.view(-1),
        cache_2d,
        cache_2d.view(torch.int32),
        num_tokens,
        kv_lora=kv_lora,
        num_tiles=num_tiles,
        rope_i32=rope_i32,
        row_bytes=cache_head_dim,
        row_i32=cache_head_dim // 4,
    )
    return True
