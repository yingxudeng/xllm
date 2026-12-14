# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""In-place Ascend Triton half-split partial RoPE kernel for MLA indexers."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_PERSISTENT_PROGS = 48


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@triton.jit
def _partial_rotary_half_2d_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    x_row_stride,
    cos_row_stride,
    sin_row_stride,
    num_tokens,
    HALF_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    d_offs = tl.arange(0, HALF_DIM)
    t_base = pid * BLOCK_T
    step = NUM_PROGS * BLOCK_T
    while t_base < num_tokens:
        t_offs = t_base + tl.arange(0, BLOCK_T)
        t_mask = t_offs < num_tokens
        m = t_mask[:, None]

        x_ptrs = x_ptr + t_offs[:, None] * x_row_stride + d_offs[None, :]
        x1 = tl.load(x_ptrs, mask=m, other=0.0)
        x2 = tl.load(x_ptrs + HALF_DIM, mask=m, other=0.0)
        c = tl.load(cos_ptr + t_offs[:, None] * cos_row_stride + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
        s = tl.load(sin_ptr + t_offs[:, None] * sin_row_stride + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        x1_f = x1.to(tl.float32)
        x2_f = x2.to(tl.float32)
        o1 = (x1_f * c - x2_f * s).to(x1.dtype)
        o2 = (x2_f * c + x1_f * s).to(x2.dtype)
        tl.store(x_ptrs, o1, mask=m)
        tl.store(x_ptrs + HALF_DIM, o2, mask=m)
        t_base += step


@triton.jit
def _partial_rotary_half_3d_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    x_tok_stride,
    x_head_stride,
    cos_row_stride,
    sin_row_stride,
    num_tokens,
    num_heads,
    HALF_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    d_offs = tl.arange(0, HALF_DIM)
    h_offs = tl.arange(0, BLOCK_H)
    t = pid
    while t < num_tokens:
        c = tl.load(cos_ptr + t * cos_row_stride + d_offs).to(tl.float32)[None, :]
        s = tl.load(sin_ptr + t * sin_row_stride + d_offs).to(tl.float32)[None, :]
        x_tok_base = x_ptr + t * x_tok_stride
        h0 = 0
        while h0 < num_heads:
            cur_h = h0 + h_offs
            m = (cur_h < num_heads)[:, None]
            ptrs = x_tok_base + cur_h[:, None] * x_head_stride + d_offs[None, :]
            x1 = tl.load(ptrs, mask=m, other=0.0)
            x2 = tl.load(ptrs + HALF_DIM, mask=m, other=0.0)
            x1_f = x1.to(tl.float32)
            x2_f = x2.to(tl.float32)
            o1 = (x1_f * c - x2_f * s).to(x1.dtype)
            o2 = (x2_f * c + x1_f * s).to(x2.dtype)
            tl.store(ptrs, o1, mask=m)
            tl.store(ptrs + HALF_DIM, o2, mask=m)
            h0 += BLOCK_H
        t += NUM_PROGS


def can_use_partial_rotary_half_inplace(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rope_dim: int,
) -> bool:
    if (
        x.device.type != "npu"
        or cos.device != x.device
        or sin.device != x.device
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or x.ndim not in (2, 3)
        or cos.ndim != 2
        or sin.ndim != 2
        or x.stride(-1) != 1
        or cos.stride(-1) != 1
        or sin.stride(-1) != 1
    ):
        return False
    half = rope_dim // 2
    return (
        rope_dim > 0
        and rope_dim % 2 == 0
        and rope_dim <= x.shape[-1]
        and _is_power_of_two(half)
        and half <= 128
        and cos.shape == (x.shape[0], half)
        and sin.shape == (x.shape[0], half)
    )


def partial_rotary_half_inplace(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rope_dim: int,
) -> torch.Tensor:
    """Apply half-split RoPE in-place to ``x[..., :rope_dim]`` without split/cat copies."""
    num_tokens = int(x.shape[0])
    if num_tokens == 0:
        return x
    half = rope_dim // 2
    if x.ndim == 2:
        block_t = 32 if num_tokens >= 128 else (8 if num_tokens >= 16 else 1)
        num_progs = min(triton.cdiv(num_tokens, block_t), _MAX_PERSISTENT_PROGS)
        _partial_rotary_half_2d_kernel[(num_progs,)](
            x,
            cos,
            sin,
            x.stride(0),
            cos.stride(0),
            sin.stride(0),
            num_tokens,
            HALF_DIM=half,
            BLOCK_T=block_t,
            NUM_PROGS=num_progs,
        )
        return x
    num_heads = int(x.shape[1])
    block_h = min(64, max(16, triton.next_power_of_2(num_heads)))
    num_progs = min(num_tokens, _MAX_PERSISTENT_PROGS)
    _partial_rotary_half_3d_kernel[(num_progs,)](
        x,
        cos,
        sin,
        x.stride(0),
        x.stride(1),
        cos.stride(0),
        sin.stride(0),
        num_tokens,
        num_heads,
        HALF_DIM=half,
        BLOCK_H=block_h,
        NUM_PROGS=num_progs,
    )
    return x
