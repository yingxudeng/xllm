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

"""Fused NPU Triton FP32-accumulated weighted expert reduction."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_BLOCK_H = 1024
_MAX_TOPK = 32
_EAGER_MIN_ELEMENTS = 1_000_000


@triton.jit(do_not_specialize=["n_tokens", "hidden"])
def _weighted_expert_sum_kernel(
    current_ptr,
    weights_ptr,
    out_ptr,
    n_tokens,
    hidden,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    pid = tl.program_id(0)
    h_tiles = (hidden + BLOCK_H - 1) // BLOCK_H
    total_tasks = n_tokens * h_tiles
    hidden64 = hidden.to(tl.int64)
    task = pid
    while task < total_tasks:
        t = task // h_tiles
        ht = task % h_tiles
        h_offs = ht * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < hidden
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        base_row = t.to(tl.int64) * TOPK
        for k in range(TOPK):
            w = tl.load(weights_ptr + base_row + k).to(tl.float32)
            vals = tl.load(current_ptr + (base_row + k) * hidden64 + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            acc += vals * w
        tl.store(out_ptr + t.to(tl.int64) * hidden64 + h_offs, acc.to(out_ptr.dtype.element_ty), mask=h_mask)
        task += NUM_PROGRAMS


def can_use_fused_weighted_expert_sum(
    current: torch.Tensor,
    flat_weights: torch.Tensor,
    n_tokens: int,
    topk: int,
    hidden: int,
    *,
    graph_mode: bool,
) -> bool:
    if current.device.type not in ("npu", "privateuseone"):
        return False
    if not current.is_contiguous() or not flat_weights.is_contiguous():
        return False
    if flat_weights.dtype != torch.float32 or current.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if topk <= 0 or topk > _MAX_TOPK or hidden <= 0:
        return False
    if not graph_mode and n_tokens * hidden < _EAGER_MIN_ELEMENTS:
        return False
    return True


def fused_weighted_expert_sum(
    current: torch.Tensor,
    flat_weights: torch.Tensor,
    n_tokens: int,
    topk: int,
    hidden: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Multiply [n_tokens*topk, hidden] expert outputs by FP32 weights and sum over topk."""
    out = torch.empty((n_tokens, hidden), dtype=out_dtype, device=current.device)
    if n_tokens == 0:
        return out
    h_tiles = (hidden + _BLOCK_H - 1) // _BLOCK_H
    num_progs = min(_NUM_VECTOR_CORES, n_tokens * h_tiles)
    _weighted_expert_sum_kernel[(num_progs,)](
        current,
        flat_weights,
        out,
        n_tokens,
        hidden,
        TOPK=topk,
        BLOCK_H=_BLOCK_H,
        NUM_PROGRAMS=num_progs,
    )
    return out
