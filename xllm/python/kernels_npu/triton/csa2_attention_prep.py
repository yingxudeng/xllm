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

"""Fused NPU Triton KV-gather and window-mask preparation for DeepSeek-V4.1 CSA2."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MAX_HEAD_DIM = 2048


@triton.jit(
    do_not_specialize=[
        "q_len",
        "sliding_window",
        "capacity",
        "swa_bs",
        "swa_cols",
        "cmp_bs",
        "cmp_cols",
        "ratio",
        "has_swa",
        "has_cmp",
        "kv_stride0",
    ]
)
def _csa2_gather_kv_f32_kernel(
    swa_flat_ptr,
    swa_bt_row_ptr,
    kv_seq_ptr,
    cmp_flat_ptr,
    cmp_bt_row_ptr,
    ctx_len_ptr,
    out_ptr,
    q_len,
    sliding_window,
    capacity,
    swa_bs,
    swa_cols,
    cmp_bs,
    cmp_cols,
    ratio,
    has_swa,
    has_cmp,
    kv_stride0,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    pid = tl.program_id(0)
    ctx_len = tl.load(ctx_len_ptr).to(tl.int64)
    prev_ctx = ctx_len - q_len.to(tl.int64)
    ratio64 = tl.maximum(ratio.to(tl.int64), tl.full([], 1, dtype=tl.int64))
    committed = tl.where(ratio > 0, ctx_len // ratio64, tl.zeros([], dtype=tl.int64))
    total_rows = sliding_window + q_len + capacity
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < HEAD_DIM
    zeros_f = tl.zeros((BLOCK_D,), dtype=tl.float32)
    zero64 = tl.zeros([], dtype=tl.int64)

    row = pid
    while row < total_rows:
        out_base = row.to(tl.int64) * HEAD_DIM
        if row < sliding_window:
            rpos = (prev_ctx - sliding_window.to(tl.int64)) + row.to(tl.int64)
            if (has_swa != 0) & (rpos >= 0):
                col = (rpos // swa_bs.to(tl.int64)) % swa_cols.to(tl.int64)
                blk = tl.maximum(tl.load(swa_bt_row_ptr + col).to(tl.int64), zero64)
                slot = blk * swa_bs.to(tl.int64) + (rpos % swa_bs.to(tl.int64))
                vals = tl.load(swa_flat_ptr + slot * HEAD_DIM + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            else:
                vals = zeros_f
        elif row < sliding_window + q_len:
            local_q = (row - sliding_window).to(tl.int64)
            if ctx_len > 0:
                vals = tl.load(kv_seq_ptr + local_q * kv_stride0.to(tl.int64) + d_offs, mask=d_mask, other=0.0).to(
                    tl.float32
                )
            else:
                vals = zeros_f
        else:
            crow = (row - sliding_window - q_len).to(tl.int64)
            if (has_cmp != 0) & (crow < committed):
                col = (crow // cmp_bs.to(tl.int64)) % cmp_cols.to(tl.int64)
                blk = tl.maximum(tl.load(cmp_bt_row_ptr + col).to(tl.int64), zero64)
                slot = blk * cmp_bs.to(tl.int64) + (crow % cmp_bs.to(tl.int64))
                vals = tl.load(cmp_flat_ptr + slot * HEAD_DIM + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            else:
                vals = zeros_f
        tl.store(out_ptr + out_base + d_offs, vals, mask=d_mask)
        row += NUM_PROGRAMS


@triton.jit(do_not_specialize=["q_len", "sliding_window", "stride_n"])
def _csa2_window_mask_i32_kernel(
    ctx_len_ptr,
    out_mask_i8_ptr,
    q_len,
    sliding_window,
    stride_n,
    BLOCK_N: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    pid = tl.program_id(0)
    ctx_len = tl.load(ctx_len_ptr).to(tl.int64)
    prev_ctx = ctx_len - q_len.to(tl.int64)
    # Column c in [0, sliding_window + q_len) has col_pos = prev_ctx - sliding_window + c.
    # For query row r (pos = prev_ctx + r), column c is visible in the causal window iff:
    #   c >= max(r + 1, sliding_window - prev_ctx)  and  c <= sliding_window + r.
    diff = sliding_window.to(tl.int64) - prev_ctx
    min_c_global = tl.minimum(
        tl.maximum(diff, tl.zeros([], dtype=tl.int64)),
        stride_n.to(tl.int64),
    ).to(tl.int32)
    n_tiles = (stride_n + BLOCK_N - 1) // BLOCK_N
    total_tasks = q_len * n_tiles
    task = pid
    while task < total_tasks:
        r = task // n_tiles
        t = task % n_tiles
        c_offs = t * BLOCK_N + tl.arange(0, BLOCK_N)
        c_mask = c_offs < stride_n
        lo_c = tl.maximum(r + 1, min_c_global)
        hi_c = sliding_window + r
        vis = (c_offs >= lo_c) & (c_offs <= hi_c)
        tl.store(out_mask_i8_ptr + r.to(tl.int64) * stride_n + c_offs, vis.to(tl.int8), mask=c_mask)
        task += NUM_PROGRAMS


def can_use_fused_csa2_attention_prep(
    kv_seq: torch.Tensor,
    swa_flat: torch.Tensor | None,
    cmp_flat: torch.Tensor | None,
    q_len: int,
) -> bool:
    if kv_seq.device.type not in ("npu", "privateuseone") or q_len <= 0:
        return False
    kv_dim = kv_seq.size(-1)
    if kv_dim <= 0 or kv_dim > _MAX_HEAD_DIM or kv_seq.stride(-1) != 1:
        return False
    if swa_flat is not None and (swa_flat.size(-1) != kv_dim or not swa_flat.is_contiguous()):
        return False
    if cmp_flat is not None and (cmp_flat.size(-1) != kv_dim or not cmp_flat.is_contiguous()):
        return False
    return True


def fused_csa2_attention_prep(
    *,
    swa_flat: torch.Tensor | None,
    swa_bt_row: torch.Tensor | None,
    swa_bs: int,
    kv_seq: torch.Tensor,
    cmp_flat: torch.Tensor | None,
    cmp_bt_row: torch.Tensor | None,
    cmp_bs: int,
    ctx_len: torch.Tensor,
    q_len: int,
    sliding_window: int,
    capacity: int,
    ratio: int,
    topk_seq: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather masked FP32 KV rows and build the exact boolean visibility mask."""
    kv_dim = kv_seq.size(-1)
    has_swa = swa_flat is not None and swa_bt_row is not None
    has_cmp = capacity > 0 and cmp_flat is not None and cmp_bt_row is not None
    cmp_rows = capacity if has_cmp else 0
    num_rows = sliding_window + q_len + cmp_rows

    kv_cat_f = torch.empty((num_rows, kv_dim), dtype=torch.float32, device=kv_seq.device)
    if num_rows > 0:
        num_progs = min(_NUM_VECTOR_CORES, num_rows)
        block_d = triton.next_power_of_2(kv_dim)
        swa_bt_c = swa_bt_row.contiguous() if has_swa and swa_bt_row is not None else kv_seq
        cmp_bt_c = cmp_bt_row.contiguous() if has_cmp and cmp_bt_row is not None else kv_seq
        _csa2_gather_kv_f32_kernel[(num_progs,)](
            swa_flat if has_swa and swa_flat is not None else kv_seq,
            swa_bt_c,
            kv_seq,
            cmp_flat if has_cmp and cmp_flat is not None else kv_seq,
            cmp_bt_c,
            ctx_len,
            kv_cat_f,
            q_len,
            sliding_window,
            cmp_rows,
            swa_bs if has_swa else 1,
            int(swa_bt_c.numel()) if has_swa else 1,
            cmp_bs if has_cmp else 1,
            int(cmp_bt_c.numel()) if has_cmp else 1,
            ratio,
            1 if has_swa else 0,
            1 if has_cmp else 0,
            kv_seq.stride(0),
            HEAD_DIM=kv_dim,
            BLOCK_D=block_d,
            NUM_PROGRAMS=num_progs,
        )

    block_n = 2048
    if has_cmp and topk_seq is not None:
        wide_bool = torch.empty((q_len, num_rows + 1), dtype=torch.bool, device=kv_seq.device)
        n_tiles = (num_rows + 1 + block_n - 1) // block_n
        np_m = min(_NUM_VECTOR_CORES, q_len * n_tiles)
        _csa2_window_mask_i32_kernel[(np_m,)](
            ctx_len,
            wide_bool.view(torch.int8),
            q_len,
            sliding_window,
            num_rows + 1,
            BLOCK_N=block_n,
            NUM_PROGRAMS=np_m,
        )
        valid = (topk_seq >= 0) & (topk_seq < num_rows)
        safe_idxs = torch.where(valid, topk_seq, num_rows)
        wide_bool.scatter_(1, safe_idxs, valid)
        row_mask = wide_bool[:, :num_rows]
    else:
        row_mask = torch.empty((q_len, num_rows), dtype=torch.bool, device=kv_seq.device)
        if num_rows > 0:
            n_tiles = (num_rows + block_n - 1) // block_n
            np_m = min(_NUM_VECTOR_CORES, q_len * n_tiles)
            _csa2_window_mask_i32_kernel[(np_m,)](
                ctx_len,
                row_mask.view(torch.int8),
                q_len,
                sliding_window,
                num_rows,
                BLOCK_N=block_n,
                NUM_PROGRAMS=np_m,
            )
    return kv_cat_f, row_mask
