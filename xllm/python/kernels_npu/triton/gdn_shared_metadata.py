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

"""Fused Ascend Triton kernels for Qwen3.5 shared-arena GDN metadata indexing."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48


@triton.jit
def _gdn_shared_prefill_roles_slab_kernel(
    rows_ptr,
    read_idx_ptr,
    write_idx_ptr,
    has_init_ptr,
    out_ptr,
    num_groups,
    batch_size,
    row_stride,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    gb = num_groups * batch_size
    g = pid
    while g < num_groups:
        conv_base = rows_ptr + (2 * g) * row_stride
        ssm_base = rows_ptr + (2 * g + 1) * row_stride
        scratch_c = tl.load(conv_base)
        scratch_s = tl.load(ssm_base)
        blk = 0
        while blk < batch_size:
            offs = blk + tl.arange(0, BLOCK_B)
            mask = offs < batch_size
            r_idx = tl.load(read_idx_ptr + offs, mask=mask, other=-1)
            w_idx = tl.load(write_idx_ptr + offs, mask=mask, other=-1)
            has_i = tl.load(has_init_ptr + offs, mask=mask, other=0) != 0

            r_valid = (r_idx > 0) & has_i
            safe_r = tl.where(r_valid, r_idx, 0)
            c_r = tl.where(r_valid, tl.load(conv_base + safe_r, mask=mask & r_valid, other=-1), -1)
            s_r = tl.where(r_valid, tl.load(ssm_base + safe_r, mask=mask & r_valid, other=-1), -1)

            w_pos = w_idx > 0
            safe_w = tl.where(w_pos, w_idx, 0)
            c_w_pos = tl.load(conv_base + safe_w, mask=mask & w_pos, other=0)
            s_w_pos = tl.load(ssm_base + safe_w, mask=mask & w_pos, other=0)
            w_zero = w_idx == 0
            c_w = tl.where(w_pos, c_w_pos, tl.where(w_zero, scratch_c, w_idx.to(scratch_c.dtype)))
            s_w = tl.where(w_pos, s_w_pos, tl.where(w_zero, scratch_s, w_idx.to(scratch_s.dtype)))

            out_off = g * batch_size + offs
            tl.store(out_ptr + 0 * gb + out_off, c_r.to(out_ptr.dtype.element_ty), mask=mask)
            tl.store(out_ptr + 1 * gb + out_off, c_w.to(out_ptr.dtype.element_ty), mask=mask)
            tl.store(out_ptr + 2 * gb + out_off, s_r.to(out_ptr.dtype.element_ty), mask=mask)
            tl.store(out_ptr + 3 * gb + out_off, s_w.to(out_ptr.dtype.element_ty), mask=mask)
            blk += BLOCK_B
        g += num_progs


@triton.jit
def _gdn_shared_state_indices_mirrored_kernel(
    rows_ptr,
    idx_ptr,
    out_ptr,
    num_groups,
    batch_size,
    row_stride,
    conv_stride_or_num,
    conv_denom,
    ssm_stride,
    pad_val,
    use_ceil_div: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    g = pid
    while g < num_groups:
        r_base = rows_ptr + g * row_stride
        o_base = out_ptr + g * (2 * batch_size)
        blk = 0
        while blk < batch_size:
            offs = blk + tl.arange(0, BLOCK_B)
            mask = offs < batch_size
            idx = tl.load(idx_ptr + offs, mask=mask, other=-1)
            valid = idx > 0
            safe_idx = tl.where(valid, idx, 0)
            slot = tl.load(r_base + safe_idx, mask=mask & valid, other=0)
            if use_ceil_div:
                num_v = slot.to(tl.int64) * conv_stride_or_num
                q = num_v // conv_denom
                r = num_v - q * conv_denom
                c_val = (q + tl.where(r != 0, 1, 0)).to(idx.dtype)
            else:
                c_val = (slot * conv_stride_or_num).to(idx.dtype)
            s_val = (slot * ssm_stride).to(idx.dtype)
            c_out = tl.where(valid, c_val, pad_val)
            s_out = tl.where(valid, s_val, pad_val)
            pair = tl.reshape(tl.join(c_out, s_out), (2 * BLOCK_B,))
            o_offs = 2 * blk + tl.arange(0, 2 * BLOCK_B)
            tl.store(o_base + o_offs, pair, mask=o_offs < (2 * batch_size))
            blk += BLOCK_B
        g += num_progs


def triton_gdn_shared_prefill_roles_slab(
    rows: torch.Tensor,
    read_indices: torch.Tensor,
    write_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    num_groups: int,
) -> torch.Tensor | None:
    """Resolve [4, num_groups, batch] (conv_r, conv_w, ssm_r, ssm_w) in 1 launch."""
    device = read_indices.device
    if (
        device.type != "npu"
        or rows.device != device
        or write_indices.device != device
        or has_initial_state.device != device
    ):
        return None
    if (
        read_indices.ndim != 1
        or write_indices.ndim != 1
        or has_initial_state.ndim != 1
        or rows.ndim != 2
        or read_indices.dtype not in (torch.int32, torch.int64)
        or write_indices.dtype != read_indices.dtype
        or rows.dtype not in (torch.int32, torch.int64)
        or has_initial_state.dtype not in (torch.bool, torch.int8, torch.uint8, torch.int32, torch.int64)
    ):
        return None
    batch_size = read_indices.numel()
    if (
        num_groups <= 0
        or batch_size == 0
        or write_indices.numel() != batch_size
        or has_initial_state.numel() != batch_size
        or rows.shape[0] != 2 * num_groups
        or rows.shape[1] == 0
    ):
        return None
    if not (
        read_indices.is_contiguous()
        and write_indices.is_contiguous()
        and has_initial_state.is_contiguous()
        and rows.stride(1) == 1
        and rows.stride(0) >= rows.shape[1]
    ):
        return None

    out = torch.empty((4, num_groups, batch_size), dtype=read_indices.dtype, device=device)
    block_b = 64 if batch_size <= 64 else 128
    grid = (min(_NUM_VECTOR_CORES, num_groups),)
    _gdn_shared_prefill_roles_slab_kernel[grid](
        rows,
        read_indices,
        write_indices,
        has_initial_state,
        out,
        num_groups,
        batch_size,
        rows.stride(0),
        BLOCK_B=block_b,
    )
    return out


def triton_gdn_shared_state_indices_mirrored(
    rows: torch.Tensor,
    indices: torch.Tensor,
    num_groups: int,
    *,
    conv_stride: int | None,
    conv_numerator: int,
    conv_denominator: int,
    ssm_stride: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Resolve mirrored shared-arena [num_groups, batch, 2] state indices in 1 launch."""
    device = indices.device
    if device.type != "npu" or rows.device != device:
        return None
    if (
        indices.ndim != 1
        or rows.ndim != 2
        or indices.dtype not in (torch.int32, torch.int64)
        or rows.dtype not in (torch.int32, torch.int64)
    ):
        return None
    batch_size = indices.numel()
    if (
        num_groups <= 0
        or batch_size == 0
        or rows.shape[0] != num_groups
        or rows.shape[1] == 0
        or not indices.is_contiguous()
        or rows.stride(1) != 1
        or rows.stride(0) < rows.shape[1]
    ):
        return None
    expected_shape = (num_groups, batch_size, 2)
    if out is not None:
        if out.device != device or out.dtype != indices.dtype or out.shape != expected_shape or not out.is_contiguous():
            return None
        target = out
    else:
        target = torch.empty(expected_shape, dtype=indices.dtype, device=device)

    use_ceil_div = conv_stride is None
    block_b = 64 if batch_size <= 64 else 128
    grid = (min(_NUM_VECTOR_CORES, num_groups),)
    _gdn_shared_state_indices_mirrored_kernel[grid](
        rows,
        indices,
        target,
        num_groups,
        batch_size,
        rows.stride(0),
        conv_numerator if use_ceil_div else conv_stride,
        conv_denominator if use_ceil_div else 1,
        ssm_stride,
        -1,
        use_ceil_div,
        BLOCK_B=block_b,
    )
    return target
