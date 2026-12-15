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

"""Fused Ascend Triton page-copy kernel for SFA KV cache layout materialization."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_BLOCK_C = 4096
_MIN_COPY_BYTES = 4 * 1024 * 1024  # 4 MiB (verified crossover on Ascend 910 A3)


@triton.jit
def _materialize_sfa_pages_i32_kernel(
    src_nope_ptr,
    src_rope_ptr,
    dst_nope_ptr,
    dst_rope_ptr,
    src_ids_ptr,
    dst_ids_ptr,
    num_pairs,
    nope_cols_i32,
    rope_cols_i32,
    nope_chunks,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    c_offs = tl.arange(0, BLOCK_C)
    tasks_per_pair = nope_chunks + 1
    total_tasks = num_pairs * tasks_per_pair

    task = pid
    while task < total_tasks:
        pair = task // tasks_per_pair
        sub = task - pair * tasks_per_pair
        pair_i64 = pair.to(tl.int64)
        src_p = tl.load(src_ids_ptr + pair_i64).to(tl.int64)
        dst_p = tl.load(dst_ids_ptr + pair_i64).to(tl.int64)
        if sub == 0:
            s_base = src_rope_ptr + src_p * rope_cols_i32
            d_base = dst_rope_ptr + dst_p * rope_cols_i32
            col = 0
            while col < rope_cols_i32:
                offs = col + c_offs
                mask = offs < rope_cols_i32
                val = tl.load(s_base + offs, mask=mask, other=0)
                tl.store(d_base + offs, val, mask=mask)
                col += BLOCK_C
        else:
            chunk = sub - 1
            offs = chunk * BLOCK_C + c_offs
            mask = offs < nope_cols_i32
            val = tl.load(src_nope_ptr + src_p * nope_cols_i32 + offs, mask=mask, other=0)
            tl.store(dst_nope_ptr + dst_p * nope_cols_i32 + offs, val, mask=mask)
        task += num_progs


def triton_materialize_sfa_pages(
    nope_cache: torch.Tensor,
    rope_cache: torch.Tensor,
    source_page_ids: torch.Tensor,
    target_page_ids: torch.Tensor,
    page_count: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Copy paged SFA nope/rope KV blocks directly from source to target page IDs.

    Replaces two ``index_select`` allocations and two ``index_copy_`` calls with
    a single persistent 48-VectorCore ``int32`` Triton pass, gated to ``>= 4 MiB``
    total copied bytes for zero regression on tiny batches.
    Returns ``(target_nope, target_rope)`` or ``None`` to fall back.
    """
    device = nope_cache.device
    if (
        device.type != "npu"
        or rope_cache.device != device
        or source_page_ids.device != device
        or target_page_ids.device != device
    ):
        return None
    if (
        nope_cache.ndim < 2
        or rope_cache.ndim < 2
        or source_page_ids.ndim != 1
        or target_page_ids.ndim != 1
        or source_page_ids.dtype not in (torch.int32, torch.int64)
        or target_page_ids.dtype not in (torch.int32, torch.int64)
    ):
        return None
    num_pairs = source_page_ids.shape[0]
    if num_pairs <= 0 or target_page_ids.shape[0] != num_pairs or page_count <= 0:
        return None
    if not (
        nope_cache.is_contiguous()
        and rope_cache.is_contiguous()
        and source_page_ids.is_contiguous()
        and target_page_ids.is_contiguous()
    ):
        return None

    nope_page_elems = nope_cache.numel() // nope_cache.shape[0]
    rope_page_elems = rope_cache.numel() // rope_cache.shape[0]
    nope_page_bytes = nope_page_elems * nope_cache.element_size()
    rope_page_bytes = rope_page_elems * rope_cache.element_size()
    if nope_page_bytes <= 0 or rope_page_bytes <= 0 or (nope_page_bytes % 4) != 0 or (rope_page_bytes % 4) != 0:
        return None

    if num_pairs * (nope_page_bytes + rope_page_bytes) < _MIN_COPY_BYTES:
        return None

    target_nope = nope_cache.new_zeros((page_count, *nope_cache.shape[1:]))
    target_rope = rope_cache.new_zeros((page_count, *rope_cache.shape[1:]))

    nope_cols_i32 = nope_page_bytes // 4
    rope_cols_i32 = rope_page_bytes // 4
    nope_chunks = (nope_cols_i32 + _BLOCK_C - 1) // _BLOCK_C
    grid = (min(_NUM_VECTOR_CORES, num_pairs * (nope_chunks + 1)),)

    _materialize_sfa_pages_i32_kernel[grid](
        nope_cache.reshape(nope_cache.shape[0], nope_page_elems).view(torch.int32),
        rope_cache.reshape(rope_cache.shape[0], rope_page_elems).view(torch.int32),
        target_nope.reshape(page_count, nope_page_elems).view(torch.int32),
        target_rope.reshape(page_count, rope_page_elems).view(torch.int32),
        source_page_ids,
        target_page_ids,
        num_pairs,
        nope_cols_i32,
        rope_cols_i32,
        nope_chunks,
        BLOCK_C=_BLOCK_C,
    )
    return target_nope, target_rope
