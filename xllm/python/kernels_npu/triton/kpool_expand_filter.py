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

"""Fused NPU Triton kernel for GLM-5.3 KPool select_topk expand, causal filter, and tail compaction."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_BLOCK_OUT = 256
# IEEE-754 float32 represents all integers up to 2^24 exactly; keys reach 2 * comb_w - 1.
_MAX_EXACT_FP32_KEY_WIDTH = 1 << 23


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "seq_len",
        "select_k",
        "kv_len",
        "out_w",
        "sel_stride_row",
        "cand_stride_row",
        "pool_stride_b",
        "kv_stride_b",
    ]
)
def _kpool_expand_filter_kernel(
    selected_ptr,
    cand_valid_ptr,
    pool_indices_ptr,
    key_valid_ptr,
    q_pos_ptr,
    attn_mask_ptr,
    out_ptr,
    key_ptr,
    batch_size,
    seq_len,
    select_k,
    kv_len,
    out_w,
    sel_stride_row,
    cand_stride_row,
    pool_stride_b,
    kv_stride_b,
    RATE: tl.constexpr,
    APPEND_TAIL: tl.constexpr,
    EMIT_KEY: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    """Expand selected pools, apply candidate/causal/key_valid filters, and optionally append causal tail."""
    pid = tl.program_id(0)
    total_rows = batch_size * seq_len
    offs = tl.arange(0, BLOCK_OUT).to(tl.int32)
    num_expanded = select_k * RATE
    tail_len: tl.constexpr = RATE - 1
    n_tiles = (out_w + BLOCK_OUT - 1) // BLOCK_OUT

    for row_idx in range(pid, total_rows, NUM_PROGRAMS):
        b = row_idx // seq_len
        row64 = row_idx.to(tl.int64)
        b64 = b.to(tl.int64)
        active = tl.load(attn_mask_ptr + row64).to(tl.int1)
        qp = tl.load(q_pos_ptr + row64).to(tl.int32)
        out_row_base = out_ptr + row64 * out_w
        sel_row_base = selected_ptr + row64 * sel_stride_row
        cand_row_base = cand_valid_ptr + row64 * cand_stride_row
        pool_b_base = pool_indices_ptr + b64 * pool_stride_b
        kv_b_base = key_valid_ptr + b64 * kv_stride_b
        tail_start = ((qp + 1) // RATE) * RATE

        for t in range(n_tiles):
            col = t * BLOCK_OUT + offs
            in_out = col < out_w
            in_exp = col < num_expanded
            k_valid = active & in_out & in_exp
            k_idx = col // RATE
            r_idx = col % RATE
            # Pure int32 vector arithmetic avoids Ascend VectorCore 64-bit scalarization.
            sel_pool = tl.load(sel_row_base + k_idx, mask=k_valid, other=0).to(tl.int32)
            c_ok = tl.load(cand_row_base + sel_pool, mask=k_valid, other=0).to(tl.int1)
            pos = tl.load(pool_b_base + sel_pool * RATE + r_idx, mask=k_valid, other=-1).to(tl.int32)
            pos = tl.where(c_ok, pos, -1)
            safe_pos = tl.minimum(tl.maximum(pos, 0), kv_len - 1)
            kv_ok = tl.load(kv_b_base + safe_pos, mask=k_valid, other=0).to(tl.int1)
            exp_val = tl.where(k_valid & (safe_pos <= qp) & kv_ok, pos, -1)
            if APPEND_TAIL:
                t_off = col - num_expanded
                t_pos = tail_start + t_off
                t_valid = active & (~in_exp) & (t_off < tail_len) & (qp >= 0) & (t_pos <= qp)
                val = tl.where(in_exp, exp_val, tl.where(t_valid, t_pos, -1))
            else:
                val = exp_val
            tl.store(out_row_base + col, val.to(tl.int64), mask=in_out)
            if EMIT_KEY:
                # Unique keys preserve relative order of valid (>=0) slots ahead of -1 holes
                # using AICore float32 topk/sort instead of slow AI_CPU stable argsort.
                sort_k = tl.where(val >= 0, col, col + out_w).to(tl.float32)
                tl.store(key_ptr + row64 * out_w + col, sort_k, mask=in_out)


def triton_kpool_expand_filter(
    selected: torch.Tensor,
    candidate_valid: torch.Tensor,
    pool_indices: torch.Tensor,
    key_valid: torch.Tensor,
    q_pos: torch.Tensor,
    attention_mask: torch.Tensor,
    kv_len: int,
    output_width: int,
    rate: int,
    append_unscored_tail: bool,
) -> torch.Tensor:
    """Fused NPU KPool pool expansion, causal/validity filtering, and optional tail compaction."""
    batch_size, seq_len, select_k = selected.shape
    total_rows = batch_size * seq_len
    device = selected.device
    if total_rows == 0 or output_width == 0:
        return torch.empty((batch_size, seq_len, output_width), dtype=torch.int64, device=device)

    sel_2d = selected.contiguous().reshape(total_rows, select_k)
    cand_2d = candidate_valid.contiguous().reshape(total_rows, candidate_valid.shape[-1])
    pool_2d = pool_indices.contiguous().reshape(batch_size, -1)
    kv_2d = key_valid.contiguous().reshape(batch_size, -1)
    q_1d = q_pos.contiguous().reshape(total_rows)
    mask_1d = attention_mask.contiguous().reshape(total_rows)
    grid = (min(_NUM_VECTOR_CORES, total_rows),)

    if not (append_unscored_tail and rate > 1):
        out = torch.empty((batch_size, seq_len, output_width), dtype=torch.int64, device=device)
        _kpool_expand_filter_kernel[grid](
            sel_2d,
            cand_2d,
            pool_2d,
            kv_2d,
            q_1d,
            mask_1d,
            out.reshape(total_rows, output_width),
            q_1d,
            batch_size,
            seq_len,
            select_k,
            kv_len,
            output_width,
            sel_2d.stride(0),
            cand_2d.stride(0),
            pool_2d.stride(0),
            kv_2d.stride(0),
            RATE=rate,
            APPEND_TAIL=False,
            EMIT_KEY=False,
            BLOCK_OUT=_BLOCK_OUT,
            NUM_PROGRAMS=_NUM_VECTOR_CORES,
        )
        return out

    comb_w = max(select_k * rate + max(rate - 1, 0), output_width)
    raw = torch.empty((batch_size, seq_len, comb_w), dtype=torch.int64, device=device)
    keys = torch.empty((batch_size, seq_len, comb_w), dtype=torch.float32, device=device)
    _kpool_expand_filter_kernel[grid](
        sel_2d,
        cand_2d,
        pool_2d,
        kv_2d,
        q_1d,
        mask_1d,
        raw.reshape(total_rows, comb_w),
        keys.reshape(total_rows, comb_w),
        batch_size,
        seq_len,
        select_k,
        kv_len,
        comb_w,
        sel_2d.stride(0),
        cand_2d.stride(0),
        pool_2d.stride(0),
        kv_2d.stride(0),
        RATE=rate,
        APPEND_TAIL=True,
        EMIT_KEY=True,
        BLOCK_OUT=_BLOCK_OUT,
        NUM_PROGRAMS=_NUM_VECTOR_CORES,
    )
    order = torch.topk(keys, k=output_width, dim=-1, largest=False, sorted=True).indices
    return torch.gather(raw, dim=-1, index=order)


def can_use_triton_kpool_expand_filter(
    device: torch.device,
    select_k: int,
    kv_len: int,
    output_width: int,
    rate: int,
    append_unscored_tail: bool,
) -> bool:
    """Check whether inputs satisfy exact int32/fp32 bounds for the NPU Triton fast path."""
    if device.type != "npu" or select_k <= 0 or kv_len <= 0 or rate <= 0 or output_width <= 0:
        return False
    if append_unscored_tail and rate > 1:
        comb_w = max(select_k * rate + max(rate - 1, 0), output_width)
        if comb_w > _MAX_EXACT_FP32_KEY_WIDTH:
            return False
    return True
