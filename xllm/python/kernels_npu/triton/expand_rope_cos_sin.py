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
"""Fused Ascend Triton kernel for interleaved half-width RoPE cos/sin expansion."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_PERSISTENT_PROGS = 48


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@triton.jit
def _expand_half_rope_cos_sin_kernel(
    in_ptr,
    cos_ptr,
    sin_ptr,
    in_row_stride,
    cos_row_stride,
    sin_row_stride,
    num_rows,
    HALF: tl.constexpr,
    FULL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    d_half = tl.arange(0, HALF)
    d_full = tl.arange(0, FULL)
    t_base = pid * BLOCK_T
    step = NUM_PROGS * BLOCK_T
    while t_base < num_rows:
        t_offs = t_base + tl.arange(0, BLOCK_T)
        m_in = (t_offs < num_rows)[:, None]
        base_in = in_ptr + t_offs[:, None] * in_row_stride

        c_half = tl.load(base_in + d_half[None, :], mask=m_in, other=0.0)
        s_half = tl.load(base_in + HALF + d_half[None, :], mask=m_in, other=0.0)

        # Interleave each element twice: [x0, x1, ...] -> [x0, x0, x1, x1, ...].
        c_full = tl.reshape(tl.join(c_half, c_half), [BLOCK_T, FULL])
        s_full = tl.reshape(tl.join(s_half, s_half), [BLOCK_T, FULL])

        tl.store(cos_ptr + t_offs[:, None] * cos_row_stride + d_full[None, :], c_full, mask=m_in)
        tl.store(sin_ptr + t_offs[:, None] * sin_row_stride + d_full[None, :], s_full, mask=m_in)
        t_base += step


def can_use_triton_expand_half_rope(cos_sin: torch.Tensor) -> bool:
    if (
        cos_sin.device.type != "npu"
        or cos_sin.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or cos_sin.ndim == 0
        or cos_sin.stride(-1) != 1
    ):
        return False
    width = int(cos_sin.shape[-1])
    half = width // 2
    return width > 0 and width % 2 == 0 and _is_power_of_two(half) and half <= 128


def triton_expand_half_rope_cos_sin(cos_sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand packed ``[..., 2*half]`` cos|sin into interleaved ``([..., 2*half], [..., 2*half])``."""
    width = int(cos_sin.shape[-1])
    half = width // 2
    out_shape = cos_sin.shape
    num_rows = int(cos_sin.numel() // width)
    cos = torch.empty(out_shape, dtype=cos_sin.dtype, device=cos_sin.device)
    sin = torch.empty(out_shape, dtype=cos_sin.dtype, device=cos_sin.device)
    if num_rows == 0:
        return cos, sin

    in_2d = cos_sin.reshape(num_rows, width)
    cos_2d = cos.reshape(num_rows, width)
    sin_2d = sin.reshape(num_rows, width)

    block_t = 32 if num_rows >= 256 else (8 if num_rows >= 16 else 1)
    num_progs = min(triton.cdiv(num_rows, block_t), _MAX_PERSISTENT_PROGS)
    _expand_half_rope_cos_sin_kernel[(num_progs,)](
        in_2d,
        cos_2d,
        sin_2d,
        in_2d.stride(0),
        cos_2d.stride(0),
        sin_2d.stride(0),
        num_rows,
        HALF=half,
        FULL=width,
        BLOCK_T=block_t,
        NUM_PROGS=num_progs,
    )
    return cos, sin
