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

"""Fused NPU Triton kernels for DeepSeek-V4.1 Engram lookback and rolling XOR hashing."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_tokens", "num_requests"])
def _engram_prep_kernel(
    input_ids_ptr,
    dead_mask_ptr,
    token_map_ptr,
    qsl_ptr,
    comp_ptr,
    req_ids_ptr,
    num_tokens,
    num_requests,
    VOCAB_SIZE: tl.constexpr,
    DEAD_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fuse token compression, dead-mask substitution, and request-index binary search."""
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = token < num_tokens
    raw_id = tl.load(input_ids_ptr + token, mask=valid, other=0).to(tl.int64)
    safe_id = tl.minimum(tl.maximum(raw_id, 0), VOCAB_SIZE - 1)
    mapped = tl.load(token_map_ptr + safe_id, mask=valid, other=0).to(tl.int32)
    is_dead = tl.load(dead_mask_ptr + token, mask=valid, other=0).to(tl.int1)
    comp = tl.where(is_dead, DEAD_ID, mapped)
    tl.store(comp_ptr + token, comp, mask=valid)

    # Upper-bound binary search over cumulative query ends, matching searchsorted(right=True).
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = tl.full((BLOCK,), num_requests, tl.int32)
    while tl.sum((valid & (lo < hi)).to(tl.int32), 0) > 0:
        active = valid & (lo < hi)
        mid = (lo + hi) // 2
        end = tl.load(qsl_ptr + tl.minimum(mid + 1, num_requests), mask=active, other=0).to(tl.int32)
        right = token >= end
        lo = tl.where(active & right, mid + 1, lo)
        hi = tl.where(active & ~right, mid, hi)
    tl.store(req_ids_ptr + token, tl.minimum(lo, tl.maximum(num_requests - 1, 0)), mask=valid)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "table_rows",
        "table_cols",
        "num_slots",
        "table_stride_row",
        "table_stride_col",
    ]
)
def _engram_lookback_kernel(
    comp_ptr,
    positions_ptr,
    req_ids_ptr,
    qsl_ptr,
    block_table_ptr,
    cache_ptr,
    lookbacks_ptr,
    num_tokens,
    table_rows,
    table_cols,
    num_slots,
    table_stride_row,
    table_stride_col,
    DEAD_ID: tl.constexpr,
    RING_BLOCK: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gather all N-gram lookback compressed ids from the current batch or SWA ring cache."""
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    shift = tl.program_id(1)
    valid = token < num_tokens
    req = tl.load(req_ids_ptr + token, mask=valid, other=0).to(tl.int64)
    start_row = tl.load(qsl_ptr + req, mask=valid, other=0).to(tl.int64)
    start_row = tl.minimum(tl.maximum(start_row, 0), tl.maximum(num_tokens - 1, 0))
    chunk_start = tl.load(positions_ptr + start_row, mask=valid, other=0).to(tl.int64)
    lookback = tl.load(positions_ptr + token, mask=valid, other=0).to(tl.int64) - shift
    in_batch = lookback >= chunk_start
    batch_row = tl.minimum(tl.maximum(token - shift, 0), tl.maximum(num_tokens - 1, 0))
    source = tl.load(comp_ptr + batch_row, mask=valid & in_batch, other=0).to(tl.int32)
    source = tl.where(in_batch, source, 0)

    if HAS_CACHE:
        need_cache = valid & (~in_batch)
        clamped = tl.maximum(lookback, 0)
        col = (clamped // RING_BLOCK) % table_cols
        req_safe = tl.minimum(tl.maximum(req, 0), tl.maximum(table_rows - 1, 0))
        blk = tl.load(
            block_table_ptr + req_safe * table_stride_row + col * table_stride_col,
            mask=need_cache,
            other=0,
        ).to(tl.int64)
        slot = tl.minimum(
            tl.maximum(blk * RING_BLOCK + clamped % RING_BLOCK, 0),
            tl.maximum(num_slots - 1, 0),
        )
        cached = tl.load(cache_ptr + slot, mask=need_cache, other=0).to(tl.int32)
        source = tl.where(in_batch, source, cached)

    out_val = tl.where(lookback < 0, DEAD_ID, source)
    tl.store(lookbacks_ptr + shift.to(tl.int64) * num_tokens + token.to(tl.int64), out_val, mask=valid)


@triton.jit(do_not_specialize=["num_tokens"])
def _engram_hash_ids_kernel(
    lookbacks_ptr,
    multipliers_ptr,
    primes_ptr,
    offsets_ptr,
    output_ptr,
    num_tokens,
    DEAD_ID: tl.constexpr,
    PAD_ID: tl.constexpr,
    DEPTH: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Apply per-layer rolling XOR hash and emit int32 bucket ids for all N-gram heads."""
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    layer = tl.program_id(1)
    head = tl.arange(0, BLOCK_H)
    valid = token < num_tokens
    token64 = token.to(tl.int64)
    num_tokens64 = num_tokens.to(tl.int64)

    current = tl.load(lookbacks_ptr + token64, mask=valid, other=PAD_ID).to(tl.int64)
    blocked = current == DEAD_ID
    mult0 = tl.load(multipliers_ptr + layer * (DEPTH + 1)).to(tl.int64)
    rolling = tl.where(blocked, PAD_ID, current) * mult0
    for shift in tl.static_range(DEPTH):
        prev = tl.load(
            lookbacks_ptr + (shift + 1) * num_tokens64 + token64,
            mask=valid,
            other=PAD_ID,
        ).to(tl.int64)
        blocked |= prev == DEAD_ID
        mult = tl.load(multipliers_ptr + layer * (DEPTH + 1) + shift + 1).to(tl.int64)
        rolling ^= tl.where(blocked, PAD_ID, prev) * mult
        col = shift * HEADS + head
        table_offset = layer * DEPTH * HEADS + col
        prime = tl.load(primes_ptr + table_offset, mask=head < HEADS, other=1).to(tl.int64)
        offset = tl.load(offsets_ptr + table_offset, mask=head < HEADS, other=0).to(tl.int64)
        rem = rolling[:, None] % prime[None, :]
        # Match Python/PyTorch non-negative modulo semantics when XOR flips the sign bit.
        hashed = tl.where(rem < 0, rem + prime[None, :], rem) + offset[None, :]
        out_off = (token64 * tl.num_programs(1) + layer)[:, None] * (DEPTH * HEADS) + col[None, :]
        tl.store(output_ptr + out_off, hashed.to(tl.int32), mask=valid[:, None] & (head[None, :] < HEADS))


def fused_engram_hash_lookback(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    dead_mask: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    cache: torch.Tensor | None,
    block_table: torch.Tensor | None,
    swa_block_size: int,
    max_ngram: int,
    pad_id: int,
    dead_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Engram N-gram hash ids and compressed token ids in 3 NPU Triton launches."""
    num_tokens = input_ids.shape[0]
    num_layers, depth, n_heads = primes.shape
    device = input_ids.device

    ids_1d = input_ids.reshape(-1).contiguous()
    dead_1d = dead_mask.reshape(-1).contiguous()
    pos_1d = positions.reshape(-1).contiguous()
    qsl_1d = query_start_loc.reshape(-1).contiguous()
    num_requests = qsl_1d.numel() - 1

    comp = torch.empty((num_tokens,), dtype=torch.int32, device=device)
    req_ids = torch.empty((num_tokens,), dtype=torch.int32, device=device)
    block = 64
    _engram_prep_kernel[(triton.cdiv(num_tokens, block),)](
        ids_1d,
        dead_1d,
        token_map.contiguous(),
        qsl_1d,
        comp,
        req_ids,
        num_tokens,
        num_requests,
        VOCAB_SIZE=token_map.numel(),
        DEAD_ID=dead_id,
        BLOCK=block,
    )

    has_cache = (
        cache is not None
        and block_table is not None
        and cache.numel() > 0
        and block_table.numel() > 0
        and swa_block_size > 0
    )
    lookbacks = torch.empty((max_ngram, num_tokens), dtype=torch.int32, device=device)
    _engram_lookback_kernel[(triton.cdiv(num_tokens, block), max_ngram)](
        comp,
        pos_1d,
        req_ids,
        qsl_1d,
        block_table if has_cache else ids_1d,
        cache.contiguous() if has_cache else ids_1d,
        lookbacks,
        num_tokens,
        block_table.shape[0] if has_cache else 0,
        block_table.shape[1] if has_cache else 0,
        cache.numel() if has_cache else 0,
        block_table.stride(0) if has_cache else 0,
        block_table.stride(1) if has_cache else 0,
        DEAD_ID=dead_id,
        RING_BLOCK=swa_block_size if has_cache else 1,
        HAS_CACHE=has_cache,
        BLOCK=block,
    )

    output = torch.empty((num_tokens, num_layers, depth * n_heads), dtype=torch.int32, device=device)
    block_t = 32
    _engram_hash_ids_kernel[(triton.cdiv(num_tokens, block_t), num_layers)](
        lookbacks,
        multipliers.contiguous(),
        primes.contiguous(),
        offsets.contiguous(),
        output,
        num_tokens,
        DEAD_ID=dead_id,
        PAD_ID=pad_id,
        DEPTH=depth,
        HEADS=n_heads,
        BLOCK_T=block_t,
        BLOCK_H=triton.next_power_of_2(n_heads),
    )
    return output, comp
