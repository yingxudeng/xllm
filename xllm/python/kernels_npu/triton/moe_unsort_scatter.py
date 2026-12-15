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

"""Fused Ascend Triton row-permutation scatter kernel for EP MoE unsorting."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MIN_SCATTER_BYTES = 1536 * 1024  # 1.5 MiB (verified crossover on Ascend 910 A3)


@triton.jit
def _perm_scatter_i32_kernel(
    out_ptr,
    src_ptr,
    order_ptr,
    num_rows,
    cols_i32,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    c_offs = tl.arange(0, BLOCK_C)
    row = pid
    while row < num_rows:
        dst = tl.load(order_ptr + row).to(tl.int64)
        s_base = src_ptr + row.to(tl.int64) * cols_i32
        d_base = out_ptr + dst * cols_i32
        col = 0
        while col < cols_i32:
            offs = col + c_offs
            mask = offs < cols_i32
            val = tl.load(s_base + offs, mask=mask, other=0)
            tl.store(d_base + offs, val, mask=mask)
            col += BLOCK_C
        row += num_progs


def _is_capturing() -> bool:
    is_cap = getattr(torch.npu, "is_current_stream_capturing", None)
    return bool(is_cap is not None and is_cap())


def triton_moe_unsort_scatter(
    expert_output: torch.Tensor,
    order: torch.Tensor,
) -> torch.Tensor | None:
    """Scatter sorted EP expert outputs back into ``order`` indices in 1 pass.

    Replaces ``unsorted = empty_like(expert_output); unsorted.index_copy_(0, order, expert_output)``
    with a persistent 48-VectorCore vectorized ``int32`` Triton scatter, gated to
    ``>= 1.5 MiB`` (or NPUGraph capture) to ensure zero regression on small batches.
    Returns ``None`` to fall back when preconditions are unmet.
    """
    device = expert_output.device
    if device.type != "npu" or order.device != device:
        return None
    if expert_output.ndim != 2 or order.ndim != 1 or order.dtype not in (torch.int32, torch.int64):
        return None
    num_rows, width = expert_output.shape
    if num_rows <= 0 or order.shape[0] != num_rows:
        return None
    if not (expert_output.is_contiguous() and order.is_contiguous()):
        return None
    row_bytes = width * expert_output.element_size()
    if row_bytes <= 0 or (row_bytes % 4) != 0:
        return None
    if num_rows * row_bytes < _MIN_SCATTER_BYTES and not _is_capturing():
        return None

    cols_i32 = row_bytes // 4
    unsorted = torch.empty_like(expert_output)
    block_c = 4096 if cols_i32 >= 4096 else 2048
    grid = (min(_NUM_VECTOR_CORES, num_rows),)
    _perm_scatter_i32_kernel[grid](
        unsorted.view(torch.int32),
        expert_output.view(torch.int32),
        order,
        num_rows,
        cols_i32,
        BLOCK_C=block_c,
    )
    return unsorted
