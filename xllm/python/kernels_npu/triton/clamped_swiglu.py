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

"""Fused Triton FP32-accumulated clamped SwiGLU kernel for Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .utils import get_vectorcore_num

_DEFAULT_VECTORCORES = 48
_BLOCK_ELEMS = 2048


@triton.jit
def _clamped_swiglu_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    num_elems,
    limit,
    HAS_LIMIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    step = num_progs * BLOCK_N
    base = pid * BLOCK_N
    while base < num_elems:
        offs = base + tl.arange(0, BLOCK_N)
        mask = offs < num_elems
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_LIMIT:
            g = tl.minimum(g, limit)
            u = tl.minimum(tl.maximum(u, -limit), limit)
        y = (g * tl.sigmoid(g)) * u
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)
        base += step


def clamped_swiglu_triton(
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    limit: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute ``(silu(clamp(gate, max=limit)) * clamp(up, -limit, limit)).to(out_dtype)`` in one launch."""
    gc = gate_proj.contiguous()
    uc = up_proj.contiguous()
    out = torch.empty(gc.shape, dtype=out_dtype, device=gc.device)
    num_elems = gc.numel()
    num_cores = get_vectorcore_num()
    if num_cores <= 0:
        num_cores = _DEFAULT_VECTORCORES
    grid = (min(triton.cdiv(num_elems, _BLOCK_ELEMS), num_cores),)
    has_limit = 0.0 < limit < 1_000_000.0
    _clamped_swiglu_kernel[grid](
        gc,
        uc,
        out,
        num_elems,
        float(limit),
        HAS_LIMIT=has_limit,
        BLOCK_N=_BLOCK_ELEMS,
    )
    return out
