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

"""Single-launch NPU Triton expert-group permute & unpack for EP MoE AllToAll."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MAX_EP_SIZE = 64
_MAX_LOCAL_EXPERTS = 64
_MAX_GROUPS = 1024


@triton.jit(do_not_specialize=["recv_rows", "ep_size", "local_experts"])
def _ep_moe_group_unpack_kernel(
    received_i32_ptr,
    counts_ptr,
    out_i32_ptr,
    out_scale_i32_ptr,
    out_order_ptr,
    out_group_list_ptr,
    recv_rows,
    ep_size,
    local_experts,
    WIDTH_I32: tl.constexpr,
    IN_STRIDE_I32: tl.constexpr,
    BLOCK_W_I32: tl.constexpr,
    BLOCK_R: tl.constexpr,
    G_PAD: tl.constexpr,
    EP_PAD: tl.constexpr,
    LE_PAD: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_groups = ep_size * local_experts
    g_offs = tl.arange(0, G_PAD)
    g_mask = g_offs < num_groups
    c_vec = tl.load(counts_ptr + g_offs, mask=g_mask, other=0).to(tl.int32)

    p_offs = tl.arange(0, EP_PAD)[:, None]
    e_offs = tl.arange(0, LE_PAD)[None, :]
    pe_mask = (p_offs < ep_size) & (e_offs < local_experts)
    c_mat = tl.load(counts_ptr + p_offs * local_experts + e_offs, mask=pe_mask, other=0).to(tl.int32)
    gl_i32 = tl.sum(c_mat, axis=0)
    e_1d = tl.arange(0, LE_PAD)

    if pid == 0:
        tl.store(out_group_list_ptr + e_1d, gl_i32.to(tl.int64), mask=e_1d < local_experts)

    if recv_rows <= 0:
        return

    rows_per_prog = (recv_rows + NUM_PROGRAMS - 1) // NUM_PROGRAMS
    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, recv_rows)
    if row_start >= row_end:
        return

    dst_cur = tl.zeros([], dtype=tl.int32)
    for e in range(local_experts):
        if dst_cur < row_end:
            e_total = tl.sum(tl.where(e_1d == e, gl_i32, 0))
            if dst_cur + e_total <= row_start:
                dst_cur += e_total
            else:
                for p in range(ep_size):
                    if dst_cur < row_end:
                        flat_idx = p * local_experts + e
                        cnt = tl.load(counts_ptr + flat_idx).to(tl.int32)
                        blk_end = dst_cur + cnt
                        if (cnt > 0) & (blk_end > row_start):
                            src_base = tl.sum(tl.where(g_offs < flat_idx, c_vec, 0))
                            lo = tl.maximum(dst_cur, row_start)
                            hi = tl.minimum(blk_end, row_end)
                            row = lo
                            while row < hi:
                                r_offs = row + tl.arange(0, BLOCK_R)
                                r_mask = r_offs < hi
                                src_rows = src_base + (r_offs - dst_cur)
                                tl.store(out_order_ptr + r_offs, src_rows.to(tl.int64), mask=r_mask)
                                s_ptrs = received_i32_ptr + src_rows.to(tl.int64) * IN_STRIDE_I32 + WIDTH_I32
                                s_vals = tl.load(s_ptrs, mask=r_mask, other=0)
                                tl.store(out_scale_i32_ptr + r_offs, s_vals, mask=r_mask)
                                for w0 in range(0, WIDTH_I32, BLOCK_W_I32):
                                    w_offs = w0 + tl.arange(0, BLOCK_W_I32)
                                    w_mask = w_offs < WIDTH_I32
                                    rw_mask = r_mask[:, None] & w_mask[None, :]
                                    in_ptrs = (
                                        received_i32_ptr
                                        + src_rows.to(tl.int64)[:, None] * IN_STRIDE_I32
                                        + w_offs[None, :]
                                    )
                                    out_ptrs = out_i32_ptr + r_offs.to(tl.int64)[:, None] * WIDTH_I32 + w_offs[None, :]
                                    vals = tl.load(in_ptrs, mask=rw_mask)
                                    tl.store(out_ptrs, vals, mask=rw_mask)
                                row += BLOCK_R
                        dst_cur = blk_end


def can_use_fused_ep_moe_group_unpack(
    received: torch.Tensor,
    received_counts: torch.Tensor,
    ep_size: int,
    local_experts: int,
    width: int,
) -> bool:
    if received.device.type not in ("npu", "privateuseone"):
        return False
    if received.dtype != torch.int8 or not received.is_contiguous():
        return False
    if received_counts.device != received.device or not received_counts.is_contiguous():
        return False
    if width <= 0 or width % 4 != 0 or received.dim() != 2 or received.shape[1] != width + 4:
        return False
    if received.numel() > 0 and received.data_ptr() % 4 != 0:
        return False
    if ep_size <= 0 or ep_size > _MAX_EP_SIZE or local_experts <= 0 or local_experts > _MAX_LOCAL_EXPERTS:
        return False
    if ep_size * local_experts > _MAX_GROUPS or received_counts.numel() != ep_size * local_experts:
        return False
    return True


def fused_ep_moe_group_unpack(
    received: torch.Tensor,
    received_counts: torch.Tensor,
    ep_size: int,
    local_experts: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reorder AllToAll source-major rows into expert-major W8A8 payloads in one launch."""
    recv_rows = int(received.shape[0])
    width_i32 = width // 4
    out_i8 = torch.empty((recv_rows, width), dtype=received.dtype, device=received.device)
    out_scale = torch.empty(recv_rows, dtype=torch.float32, device=received.device)
    out_order = torch.empty(recv_rows, dtype=torch.int64, device=received.device)
    group_list = torch.empty(local_experts, dtype=torch.int64, device=received.device)

    received_i32 = received.view(torch.int32)
    num_progs = min(_NUM_VECTOR_CORES, max(1, recv_rows))
    g_pad = triton.next_power_of_2(max(16, ep_size * local_experts))
    ep_pad = triton.next_power_of_2(max(4, ep_size))
    le_pad = triton.next_power_of_2(max(4, local_experts))
    block_w_i32 = min(2048, triton.next_power_of_2(width_i32))
    _ep_moe_group_unpack_kernel[(num_progs,)](
        received_i32,
        received_counts,
        out_i8.view(torch.int32),
        out_scale.view(torch.int32),
        out_order,
        group_list,
        recv_rows,
        ep_size,
        local_experts,
        WIDTH_I32=width_i32,
        IN_STRIDE_I32=width_i32 + 1,
        BLOCK_W_I32=block_w_i32,
        BLOCK_R=4,
        G_PAD=g_pad,
        EP_PAD=ep_pad,
        LE_PAD=le_pad,
        NUM_PROGRAMS=num_progs,
    )
    return out_i8, out_scale, out_order, group_list
