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
"""Fused Ascend Triton preparation of KDA recurrent decode inputs.

Fuses the five per-layer tensor materializations ahead of recurrent_kda —
splitting conv_out into contiguous BF16 (q, k, v) and casting
(gate, beta) into contiguous FP32 — into a single persistent 48-core
VectorCore launch.  Gated to ACL/NPU graph capture & replay so eager calls
incur zero Python dispatch overhead.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from xllm.python.model_executor.forward_context import in_acl_graph

_NPU_NUM_VECTOR_CORES = 48
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "qkv_dim",
        "num_heads",
        "conv_row_stride",
        "gate_row_stride",
        "beta_row_stride",
    ]
)
def _kda_prepare_decode_inputs_kernel(
    conv_ptr,
    gate_ptr,
    beta_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    b_ptr,
    num_tokens,
    qkv_dim,
    num_heads,
    conv_row_stride,
    gate_row_stride,
    beta_row_stride,
    BLOCK_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    tiles_per_tok = tl.cdiv(qkv_dim, BLOCK_D)
    total_tiles = num_tokens * tiles_per_tok
    d_offs = tl.arange(0, BLOCK_D)
    h_offs = tl.arange(0, BLOCK_H)

    qkv_dim64 = qkv_dim.to(tl.int64)
    nh64 = num_heads.to(tl.int64)
    conv_stride64 = conv_row_stride.to(tl.int64)
    gate_stride64 = gate_row_stride.to(tl.int64)
    beta_stride64 = beta_row_stride.to(tl.int64)

    task = pid
    while task < total_tiles:
        tok = task // tiles_per_tok
        tile = task - tok * tiles_per_tok
        col = tile * BLOCK_D + d_offs
        mask = col < qkv_dim

        tok64 = tok.to(tl.int64)
        c_base = tok64 * conv_stride64
        g_in_base = tok64 * gate_stride64
        out_base = tok64 * qkv_dim64

        q_val = tl.load(conv_ptr + c_base + col, mask=mask, other=0.0).to(tl.bfloat16)
        k_val = tl.load(conv_ptr + c_base + qkv_dim64 + col, mask=mask, other=0.0).to(tl.bfloat16)
        v_val = tl.load(conv_ptr + c_base + 2 * qkv_dim64 + col, mask=mask, other=0.0).to(tl.bfloat16)
        g_val = tl.load(gate_ptr + g_in_base + col, mask=mask, other=0.0).to(tl.float32)

        tl.store(q_ptr + out_base + col, q_val, mask=mask)
        tl.store(k_ptr + out_base + col, k_val, mask=mask)
        tl.store(v_ptr + out_base + col, v_val, mask=mask)
        tl.store(g_ptr + out_base + col, g_val, mask=mask)

        if tile == 0:
            h_mask = h_offs < num_heads
            b_in_base = tok64 * beta_stride64
            b_out_base = tok64 * nh64
            b_val = tl.load(beta_ptr + b_in_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            tl.store(b_ptr + b_out_base + h_offs, b_val, mask=h_mask)

        task += nprogs


def _as_row_major_2d(tensor: torch.Tensor, rows: int, cols: int) -> torch.Tensor | None:
    """Return a 2-D view [rows, cols] with unit inner stride, or None."""
    try:
        view = tensor.view(rows, cols)
    except RuntimeError:
        return None
    if view.stride(-1) != 1:
        return None
    return view


def triton_kda_prepare_decode_inputs(
    conv_out: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    num_heads: int,
    head_dim: int,
    *,
    force: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fuse Q/K/V split+BF16-cast and gate/beta FP32-cast for recurrent_kda.

    Returns (q, k, v, g, b) with contiguous shapes [T, num_heads, head_dim]
    (BF16 for Q/K/V, FP32 for g) and [T, num_heads] (FP32 for b), or
    None when the inputs are ineligible so the caller falls back to PyTorch.
    """
    if not force and not in_acl_graph():
        return None
    device = conv_out.device
    if device.type != "npu" or gate.device != device or beta.device != device:
        return None
    if (
        conv_out.dtype not in _SUPPORTED_DTYPES
        or gate.dtype not in _SUPPORTED_DTYPES
        or beta.dtype not in _SUPPORTED_DTYPES
    ):
        return None
    qkv_dim = num_heads * head_dim
    if qkv_dim <= 0 or num_heads <= 0 or num_heads > 256:
        return None
    total_conv_elems = conv_out.numel()
    if total_conv_elems == 0 or total_conv_elems % (3 * qkv_dim) != 0:
        return None
    num_tokens = total_conv_elems // (3 * qkv_dim)
    if gate.numel() != num_tokens * qkv_dim or beta.numel() != num_tokens * num_heads:
        return None

    conv_2d = _as_row_major_2d(conv_out, num_tokens, 3 * qkv_dim)
    gate_2d = _as_row_major_2d(gate, num_tokens, qkv_dim)
    beta_2d = _as_row_major_2d(beta, num_tokens, num_heads)
    if conv_2d is None or gate_2d is None or beta_2d is None:
        return None

    q = torch.empty((num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    k = torch.empty((num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    v = torch.empty((num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    g = torch.empty((num_tokens, num_heads, head_dim), dtype=torch.float32, device=device)
    b = torch.empty((num_tokens, num_heads), dtype=torch.float32, device=device)

    if num_tokens <= 4:
        block_d = 256
    elif num_tokens <= 16:
        block_d = 512
    else:
        block_d = 1024 if qkv_dim >= 1024 else 512
    block_h = max(16, 1 << (num_heads - 1).bit_length())
    tiles = num_tokens * ((qkv_dim + block_d - 1) // block_d)
    grid = (min(_NPU_NUM_VECTOR_CORES, tiles),)
    _kda_prepare_decode_inputs_kernel[grid](
        conv_2d,
        gate_2d,
        beta_2d,
        q,
        k,
        v,
        g,
        b,
        num_tokens,
        qkv_dim,
        num_heads,
        conv_2d.stride(0),
        gate_2d.stride(0),
        beta_2d.stride(0),
        BLOCK_D=block_d,
        BLOCK_H=block_h,
    )
    return q, k, v, g, b
