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

"""Fused NPU Triton online-softmax pooling kernel for DeepSeek-V4.1 CSA2 KV compression."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48


@triton.jit(do_not_specialize=["capacity", "q_len", "table_cols", "block_size"])
def _csa2_compress_pool_kernel(
    kv_seq_ptr,
    score_seq_ptr,
    kv_state_ptr,
    score_state_ptr,
    bt_row_ptr,
    group_idx_ptr,
    prev_ctx_ptr,
    out_ptr,
    capacity,
    q_len,
    table_cols,
    block_size,
    RATIO: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_STATE: tl.constexpr,
    HAS_BT: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    """Pool RATIO members per committed group using single-source reads and online FP32 softmax."""
    pid = tl.program_id(0)
    d_tiles = (DIM + BLOCK_D - 1) // BLOCK_D
    total_work = capacity * d_tiles
    d_offs = tl.arange(0, BLOCK_D).to(tl.int32)
    prev_ctx = tl.load(prev_ctx_ptr).to(tl.int64)
    q_len64 = q_len.to(tl.int64)
    bs64 = block_size.to(tl.int64)
    tc64 = table_cols.to(tl.int64)
    zero64 = prev_ctx - prev_ctx

    for work in range(pid, total_work, NUM_PROGRAMS):
        g = work // d_tiles
        dt = work % d_tiles
        cols = dt * BLOCK_D + d_offs
        d_mask = cols < DIM
        g_idx = tl.load(group_idx_ptr + g).to(tl.int64)
        base_pos = g_idx * RATIO

        m_val = tl.full((BLOCK_D,), float("-inf"), tl.float32)
        denom = tl.zeros((BLOCK_D,), tl.float32)
        acc = tl.zeros((BLOCK_D,), tl.float32)

        for r in range(RATIO):
            m_pos = base_pos + r
            if (not HAS_STATE) or (m_pos >= prev_ctx):
                row = tl.minimum(tl.maximum(m_pos - prev_ctx, zero64), q_len64 - 1)
                off = row * DIM + cols
                sc = tl.load(score_seq_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
                kv = tl.load(kv_seq_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
            else:
                p_pos = tl.maximum(m_pos, zero64)
                if HAS_BT:
                    col_b = (p_pos // bs64) % tc64
                    blk = tl.maximum(tl.load(bt_row_ptr + col_b).to(tl.int64), zero64)
                    slot = blk * bs64 + (p_pos % bs64)
                else:
                    slot = p_pos % bs64
                off = slot * DIM + cols
                sc = tl.load(score_state_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
                kv = tl.load(kv_state_ptr + off, mask=d_mask, other=0.0).to(tl.float32)

            new_m = tl.maximum(m_val, sc)
            alpha = tl.exp(m_val - new_m)
            beta = tl.exp(sc - new_m)
            denom = denom * alpha + beta
            acc = acc * alpha + kv * beta
            m_val = new_m

        out_val = (acc / denom).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + g.to(tl.int64) * DIM + cols, out_val, mask=d_mask)


def can_use_triton_csa2_compress_pool(
    kv_seq: torch.Tensor,
    score_seq: torch.Tensor,
    ratio: int,
    block_size: int,
) -> bool:
    """Check whether inputs satisfy the fused NPU Triton CSA2 compressor pooling path."""
    return (
        kv_seq.device.type == "npu"
        and kv_seq.ndim == 2
        and score_seq.shape == kv_seq.shape
        and kv_seq.size(0) > 0
        and kv_seq.size(1) > 0
        and ratio > 1
        and block_size > 0
    )


def fused_csa2_compress_pool(
    kv_seq: torch.Tensor,
    score_seq: torch.Tensor,
    kv_state_flat: torch.Tensor | None,
    score_state_flat: torch.Tensor | None,
    block_table_row: torch.Tensor | None,
    prev_ctx: torch.Tensor,
    group_idx: torch.Tensor,
    ratio: int,
    block_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fuse member source selection, softmax gating, and weighted sum into 1 NPU Triton launch."""
    cap = group_idx.numel()
    q_len, dim = kv_seq.shape
    out = torch.empty((cap, dim), dtype=out_dtype, device=kv_seq.device)
    if cap == 0:
        return out
    has_state = kv_state_flat is not None and score_state_flat is not None
    has_bt = has_state and block_table_row is not None and block_table_row.numel() > 0
    bt_ptr = block_table_row.contiguous() if has_bt else group_idx
    block_d = min(triton.next_power_of_2(dim), 1024)
    d_tiles = triton.cdiv(dim, block_d)
    grid = (min(_NUM_VECTOR_CORES, cap * d_tiles),)
    _csa2_compress_pool_kernel[grid](
        kv_seq.contiguous(),
        score_seq.contiguous(),
        kv_state_flat.contiguous() if has_state else kv_seq,
        score_state_flat.contiguous() if has_state else score_seq,
        bt_ptr,
        group_idx.contiguous(),
        prev_ctx.reshape(1).contiguous(),
        out,
        cap,
        q_len,
        block_table_row.numel() if has_bt else 1,
        block_size,
        RATIO=ratio,
        DIM=dim,
        BLOCK_D=block_d,
        HAS_STATE=has_state,
        HAS_BT=has_bt,
        NUM_PROGRAMS=_NUM_VECTOR_CORES,
    )
    return out
