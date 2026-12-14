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

"""Fused Ascend Triton indexed RMSNorm-AdaLN and gated residual kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MAX_1PASS_DIM = 8192
_MIN_STANDALONE_RES_ELEMS = 32_000_000


@triton.jit
def _indexed_rms_adaln_kernel(
    x_ptr,
    w_ptr,
    idx_ptr,
    scale_ptr,
    shift_ptr,
    out_ptr,
    eps,
    num_rows,
    hidden_dim,
    BLOCK_D: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < hidden_dim
    weight = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    for row in range(pid, num_rows, NUM_PROGS):
        row_base = row * hidden_dim
        mod_id = tl.load(idx_ptr + row).to(tl.int64)
        mod_base = mod_id * hidden_dim
        x = tl.load(x_ptr + row_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / hidden_dim + eps)
        scale = tl.load(scale_ptr + mod_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        shift = tl.load(shift_ptr + mod_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        y = (x * inv_rms * weight) * (1.0 + scale) + shift
        tl.store(out_ptr + row_base + d_offs, y.to(out_ptr.dtype.element_ty), mask=d_mask)


@triton.jit
def _indexed_gated_res_adaln_kernel(
    x_ptr,
    branch_ptr,
    w_ptr,
    idx_ptr,
    gate_ptr,
    scale_ptr,
    shift_ptr,
    h_out_ptr,
    norm_out_ptr,
    eps,
    num_rows,
    hidden_dim,
    BLOCK_D: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < hidden_dim
    weight = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    for row in range(pid, num_rows, NUM_PROGS):
        row_base = row * hidden_dim
        mod_id = tl.load(idx_ptr + row).to(tl.int64)
        mod_base = mod_id * hidden_dim
        x = tl.load(x_ptr + row_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        branch = tl.load(branch_ptr + row_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + mod_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        h = (x + gate * branch).to(h_out_ptr.dtype.element_ty)
        tl.store(h_out_ptr + row_base + d_offs, h, mask=d_mask)
        hf = h.to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(hf * hf, axis=0) / hidden_dim + eps)
        scale = tl.load(scale_ptr + mod_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        shift = tl.load(shift_ptr + mod_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        y = (hf * inv_rms * weight) * (1.0 + scale) + shift
        tl.store(norm_out_ptr + row_base + d_offs, y.to(norm_out_ptr.dtype.element_ty), mask=d_mask)


@triton.jit
def _indexed_gated_res_kernel(
    x_ptr,
    branch_ptr,
    idx_ptr,
    gate_ptr,
    out_ptr,
    num_rows,
    hidden_dim,
    BLOCK_D: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < hidden_dim
    for row in range(pid, num_rows, NUM_PROGS):
        row_base = row * hidden_dim
        mod_id = tl.load(idx_ptr + row).to(tl.int64)
        mod_base = mod_id * hidden_dim
        x = tl.load(x_ptr + row_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        branch = tl.load(branch_ptr + row_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + mod_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        y = x + gate * branch
        tl.store(out_ptr + row_base + d_offs, y.to(out_ptr.dtype.element_ty), mask=d_mask)


def _block_dim(hidden_dim: int) -> int:
    return max(64, 1 << (hidden_dim - 1).bit_length())


def triton_indexed_rms_adaln(
    hidden: torch.Tensor,
    modulation_indices: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor | None:
    """Compute ``rms_norm(hidden, norm_weight, eps) * (1 + scale[idx]) + shift[idx]``
    in one VectorCore pass without materializing full-sequence indexed scale/shift tensors.
    """
    if (
        hidden.device.type != "npu"
        or hidden.ndim != 3
        or hidden.size(0) != 1
        or hidden.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or not hidden.is_contiguous()
        or scale.dtype != hidden.dtype
        or shift.dtype != hidden.dtype
        or norm_weight.dtype != hidden.dtype
    ):
        return None
    num_rows, hidden_dim = int(hidden.size(1)), int(hidden.size(2))
    if (
        num_rows <= 0
        or hidden_dim <= 0
        or hidden_dim > _MAX_1PASS_DIM
        or modulation_indices.shape != (num_rows,)
        or norm_weight.shape != (hidden_dim,)
        or scale.ndim != 2
        or scale.size(1) != hidden_dim
        or shift.shape != scale.shape
    ):
        return None

    idx_c = modulation_indices.contiguous()
    w_c = norm_weight.contiguous()
    sc_c = scale.contiguous()
    sh_c = shift.contiguous()
    block_d = _block_dim(hidden_dim)
    num_progs = min(_NUM_VECTOR_CORES, num_rows)
    out = torch.empty_like(hidden)
    _indexed_rms_adaln_kernel[(num_progs,)](
        hidden, w_c, idx_c, sc_c, sh_c, out, float(eps), num_rows, hidden_dim, BLOCK_D=block_d, NUM_PROGS=num_progs
    )
    return out


def triton_indexed_gated_res_adaln(
    hidden: torch.Tensor,
    branch: torch.Tensor,
    modulation_indices: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse ``h = hidden + gate[idx] * branch`` and
    ``out = rms_norm(h, norm_weight, eps) * (1 + scale[idx]) + shift[idx]``.
    """
    if (
        hidden.device.type != "npu"
        or hidden.ndim != 3
        or hidden.size(0) != 1
        or hidden.shape != branch.shape
        or hidden.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or branch.dtype != hidden.dtype
        or not hidden.is_contiguous()
        or not branch.is_contiguous()
        or gate.dtype != hidden.dtype
        or scale.dtype != hidden.dtype
        or shift.dtype != hidden.dtype
        or norm_weight.dtype != hidden.dtype
    ):
        return None
    num_rows, hidden_dim = int(hidden.size(1)), int(hidden.size(2))
    if (
        num_rows <= 0
        or hidden_dim <= 0
        or hidden_dim > _MAX_1PASS_DIM
        or modulation_indices.shape != (num_rows,)
        or norm_weight.shape != (hidden_dim,)
        or gate.ndim != 2
        or gate.size(1) != hidden_dim
        or scale.shape != gate.shape
        or shift.shape != gate.shape
    ):
        return None

    idx_c = modulation_indices.contiguous()
    w_c = norm_weight.contiguous()
    g_c = gate.contiguous()
    sc_c = scale.contiguous()
    sh_c = shift.contiguous()
    block_d = _block_dim(hidden_dim)
    num_progs = min(_NUM_VECTOR_CORES, num_rows)
    h_out = torch.empty_like(hidden)
    norm_out = torch.empty_like(hidden)
    _indexed_gated_res_adaln_kernel[(num_progs,)](
        hidden,
        branch,
        w_c,
        idx_c,
        g_c,
        sc_c,
        sh_c,
        h_out,
        norm_out,
        float(eps),
        num_rows,
        hidden_dim,
        BLOCK_D=block_d,
        NUM_PROGS=num_progs,
    )
    return h_out, norm_out


def triton_indexed_gated_residual(
    hidden: torch.Tensor,
    branch: torch.Tensor,
    modulation_indices: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor | None:
    """Compute ``hidden + gate[idx] * branch`` in one pass for large sequences."""
    if (
        hidden.device.type != "npu"
        or hidden.ndim != 3
        or hidden.size(0) != 1
        or hidden.shape != branch.shape
        or hidden.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or branch.dtype != hidden.dtype
        or gate.dtype != hidden.dtype
        or not hidden.is_contiguous()
        or not branch.is_contiguous()
    ):
        return None
    num_rows, hidden_dim = int(hidden.size(1)), int(hidden.size(2))
    if (
        num_rows <= 0
        or hidden_dim <= 0
        or hidden_dim > _MAX_1PASS_DIM
        or num_rows * hidden_dim < _MIN_STANDALONE_RES_ELEMS
        or modulation_indices.shape != (num_rows,)
        or gate.ndim != 2
        or gate.size(1) != hidden_dim
    ):
        return None

    idx_c = modulation_indices.contiguous()
    g_c = gate.contiguous()
    block_d = _block_dim(hidden_dim)
    num_progs = min(_NUM_VECTOR_CORES, num_rows)
    out = torch.empty_like(hidden)
    _indexed_gated_res_kernel[(num_progs,)](
        hidden, branch, idx_c, g_c, out, num_rows, hidden_dim, BLOCK_D=block_d, NUM_PROGS=num_progs
    )
    return out
