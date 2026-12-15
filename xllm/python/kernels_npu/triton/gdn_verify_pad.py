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

"""Fused Ascend Triton 4-tensor verify padding kernel for Qwen3.5 GDN."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MAX_AB_ELEMS = 256


@triton.jit
def _gdn_verify_pad4_d2p_kernel(
    qkv_in_ptr,
    a_in_ptr,
    b_in_ptr,
    z_in_ptr,
    qkv_out_ptr,
    a_out_ptr,
    b_out_ptr,
    z_out_ptr,
    d2p_ptr,
    num_packed,
    total_dense,
    qkv_i32,
    z_i32,
    a_elems,
    b_elems,
    BLOCK_C: tl.constexpr,
    BLOCK_AB: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    c_offs = tl.arange(0, BLOCK_C)
    ab_offs = tl.arange(0, BLOCK_AB)
    a_mask = ab_offs < a_elems
    b_mask = ab_offs < b_elems
    zeros_i32 = tl.zeros([BLOCK_C], dtype=tl.int32)
    zeros_a = tl.zeros([BLOCK_AB], dtype=a_out_ptr.dtype.element_ty)
    zeros_b = tl.zeros([BLOCK_AB], dtype=b_out_ptr.dtype.element_ty)

    d = pid
    while d < total_dense:
        src = tl.load(d2p_ptr + d).to(tl.int64)
        d_i64 = d.to(tl.int64)
        if src >= 0 and src < num_packed:
            col = 0
            while col < qkv_i32:
                offs = col + c_offs
                mask = offs < qkv_i32
                val = tl.load(qkv_in_ptr + src * qkv_i32 + offs, mask=mask, other=0)
                tl.store(qkv_out_ptr + d_i64 * qkv_i32 + offs, val, mask=mask)
                col += BLOCK_C
            col = 0
            while col < z_i32:
                offs = col + c_offs
                mask = offs < z_i32
                val = tl.load(z_in_ptr + src * z_i32 + offs, mask=mask, other=0)
                tl.store(z_out_ptr + d_i64 * z_i32 + offs, val, mask=mask)
                col += BLOCK_C
            av = tl.load(a_in_ptr + src * a_elems + ab_offs, mask=a_mask, other=0)
            bv = tl.load(b_in_ptr + src * b_elems + ab_offs, mask=b_mask, other=0)
            tl.store(a_out_ptr + d_i64 * a_elems + ab_offs, av, mask=a_mask)
            tl.store(b_out_ptr + d_i64 * b_elems + ab_offs, bv, mask=b_mask)
        else:
            col = 0
            while col < qkv_i32:
                offs = col + c_offs
                mask = offs < qkv_i32
                tl.store(qkv_out_ptr + d_i64 * qkv_i32 + offs, zeros_i32, mask=mask)
                col += BLOCK_C
            col = 0
            while col < z_i32:
                offs = col + c_offs
                mask = offs < z_i32
                tl.store(z_out_ptr + d_i64 * z_i32 + offs, zeros_i32, mask=mask)
                col += BLOCK_C
            tl.store(a_out_ptr + d_i64 * a_elems + ab_offs, zeros_a, mask=a_mask)
            tl.store(b_out_ptr + d_i64 * b_elems + ab_offs, zeros_b, mask=b_mask)
        d += num_progs


def triton_gdn_verify_pad4(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    z: torch.Tensor,
    dense_to_packed: torch.Tensor,
    batch_size: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fuse 4-tensor GDN verify dense_to_packed gather + zero-padding into 1 kernel.

    Replaces four ``cat((t, zeros_like(t[:1]))) + index_select(0, dense_to_packed)``
    chains across all 48 Qwen3.5 GDN layers with a single persistent Triton launch.
    Returns reshaped ``(mixed_qkv, a, b, z)`` of leading shape ``(batch_size, width, ...)``,
    or ``None`` to fall back when preconditions are unmet.
    """
    device = mixed_qkv.device
    if (
        device.type != "npu"
        or a.device != device
        or b.device != device
        or z.device != device
        or dense_to_packed.device != device
    ):
        return None
    if dense_to_packed.ndim != 1 or dense_to_packed.dtype not in (torch.int32, torch.int64):
        return None
    total_dense = batch_size * width
    num_packed = mixed_qkv.shape[0]
    if (
        batch_size <= 0
        or width <= 0
        or num_packed <= 0
        or dense_to_packed.shape[0] != total_dense
        or a.shape[0] != num_packed
        or b.shape[0] != num_packed
        or z.shape[0] != num_packed
    ):
        return None
    if not (
        mixed_qkv.is_contiguous()
        and a.is_contiguous()
        and b.is_contiguous()
        and z.is_contiguous()
        and dense_to_packed.is_contiguous()
    ):
        return None

    qkv_row_elems = mixed_qkv.numel() // num_packed
    z_row_elems = z.numel() // num_packed
    a_row_elems = a.numel() // num_packed
    b_row_elems = b.numel() // num_packed
    qkv_row_bytes = qkv_row_elems * mixed_qkv.element_size()
    z_row_bytes = z_row_elems * z.element_size()
    if (
        qkv_row_bytes <= 0
        or z_row_bytes <= 0
        or (qkv_row_bytes % 4) != 0
        or (z_row_bytes % 4) != 0
        or a_row_elems <= 0
        or b_row_elems <= 0
        or max(a_row_elems, b_row_elems) > _MAX_AB_ELEMS
    ):
        return None

    qkv_i32 = qkv_row_bytes // 4
    z_i32 = z_row_bytes // 4
    block_c = 4096 if max(qkv_i32, z_i32) >= 4096 else 2048
    block_ab = triton.next_power_of_2(max(a_row_elems, b_row_elems))

    qkv_out = torch.empty((total_dense, *mixed_qkv.shape[1:]), dtype=mixed_qkv.dtype, device=device)
    a_out = torch.empty((total_dense, *a.shape[1:]), dtype=a.dtype, device=device)
    b_out = torch.empty((total_dense, *b.shape[1:]), dtype=b.dtype, device=device)
    z_out = torch.empty((total_dense, *z.shape[1:]), dtype=z.dtype, device=device)

    grid = (min(_NUM_VECTOR_CORES, total_dense),)
    _gdn_verify_pad4_d2p_kernel[grid](
        mixed_qkv.reshape(num_packed, qkv_row_elems).view(torch.int32),
        a.reshape(num_packed, a_row_elems),
        b.reshape(num_packed, b_row_elems),
        z.reshape(num_packed, z_row_elems).view(torch.int32),
        qkv_out.reshape(total_dense, qkv_row_elems).view(torch.int32),
        a_out.reshape(total_dense, a_row_elems),
        b_out.reshape(total_dense, b_row_elems),
        z_out.reshape(total_dense, z_row_elems).view(torch.int32),
        dense_to_packed,
        num_packed,
        total_dense,
        qkv_i32,
        z_i32,
        a_row_elems,
        b_row_elems,
        BLOCK_C=block_c,
        BLOCK_AB=block_ab,
    )
    return (
        qkv_out.reshape(batch_size, width, *mixed_qkv.shape[1:]),
        a_out.reshape(batch_size, width, *a.shape[1:]),
        b_out.reshape(batch_size, width, *b.shape[1:]),
        z_out.reshape(batch_size, width, *z.shape[1:]),
    )
