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
"""Fused Ascend Triton clamped SwiGLU kernel for GLM-5.3-VL VisionPatchMerger."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_PERSISTENT_PROGS = 48
_BLOCK_D = 1024


@triton.jit
def _merger_clamped_swiglu_kernel(
    gate_up_ptr,
    out_ptr,
    in_row_stride,
    out_row_stride,
    num_rows,
    inter_dim,
    limit,
    BLOCK_D: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid
    while row < num_rows:
        g_base = gate_up_ptr + row * in_row_stride
        u_base = g_base + inter_dim
        o_base = out_ptr + row * out_row_stride
        col = 0
        while col < inter_dim:
            offs = col + tl.arange(0, BLOCK_D)
            m = offs < inter_dim
            g = tl.load(g_base + offs, mask=m, other=0.0).to(tl.float32)
            u = tl.load(u_base + offs, mask=m, other=0.0).to(tl.float32)
            g = tl.minimum(g, limit)
            u = tl.maximum(tl.minimum(u, limit), -limit)
            y = (g * tl.sigmoid(g)) * u
            tl.store(o_base + offs, y, mask=m)
            col += BLOCK_D
        row += NUM_PROGS


def triton_merger_clamped_swiglu(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    """Fuse clamped gate, clamped up, and SiLU multiplication on packed [N, 2*I] input."""
    num_rows = int(gate_up.shape[0])
    inter_dim = int(gate_up.shape[1]) // 2
    out = torch.empty((num_rows, inter_dim), dtype=gate_up.dtype, device=gate_up.device)
    if num_rows == 0 or inter_dim == 0:
        return out
    num_progs = min(num_rows, _MAX_PERSISTENT_PROGS)
    _merger_clamped_swiglu_kernel[(num_progs,)](
        gate_up,
        out,
        gate_up.stride(0),
        out.stride(0),
        num_rows,
        inter_dim,
        float(limit),
        BLOCK_D=_BLOCK_D,
        NUM_PROGS=num_progs,
    )
    return out
