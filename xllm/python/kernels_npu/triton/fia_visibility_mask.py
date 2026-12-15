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

"""Single-launch Ascend Triton kernel for live FIA visibility masks."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_PERSISTENT_PROGS = 48
_MAX_BLOCK_K = 2048


@triton.jit
def _fia_visibility_mask_kernel(
    lengths_ptr,
    out_ptr,
    batch_size,
    query_width: tl.constexpr,
    kv_capacity,
    sliding_window: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    total_rows = batch_size * query_width
    row = pid
    while row < total_rows:
        b = row // query_width
        q = row - b * query_width
        length = tl.load(lengths_ptr + b).to(tl.int32)
        qpos = length - query_width + q
        if CAUSAL and query_width > 1:
            upper = qpos + 1
        else:
            upper = length
        has_window = sliding_window > 0
        lower = qpos - sliding_window
        row_base = row * kv_capacity
        for k_start in range(0, kv_capacity, BLOCK_K):
            k = k_start + tl.arange(0, BLOCK_K)
            in_k = k < kv_capacity
            masked = k >= upper
            if has_window:
                masked = masked | (k <= lower)
            tl.store(out_ptr + row_base + k, masked, mask=in_k)
        row += NUM_PROGS


def _is_graph_capturing() -> bool:
    npu = getattr(torch, "npu", None)
    fn = getattr(npu, "is_current_stream_capturing", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def triton_fia_visibility_mask(
    kv_lengths: torch.Tensor,
    query_width: int,
    kv_capacity: int,
    *,
    causal: bool = False,
    sliding_window: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Materialize a ``[B, 1, Q, K]`` boolean FIA visibility mask in one launch.

    Returns ``None`` on CPU or when the eager single-comparison path is faster
    than a Triton launch (non-capturing ``Q == 1`` without sliding window).
    """
    if (
        kv_lengths.device.type not in ("npu", "privateuseone")
        or kv_lengths.dtype not in (torch.int32, torch.int64)
        or kv_lengths.numel() <= 0
        or query_width <= 0
        or kv_capacity <= 0
    ):
        return None

    has_multi_op = sliding_window > 0 or (causal and query_width > 1)
    if not has_multi_op and not _is_graph_capturing():
        return None

    lengths_1d = kv_lengths.reshape(-1)
    if not lengths_1d.is_contiguous():
        lengths_1d = lengths_1d.contiguous()
    batch_size = int(lengths_1d.numel())
    expected_shape = (batch_size, 1, query_width, kv_capacity)

    if out is None:
        out = torch.empty(expected_shape, dtype=torch.bool, device=lengths_1d.device)
    elif (
        tuple(out.shape) != expected_shape
        or out.dtype != torch.bool
        or out.device != lengths_1d.device
        or not out.is_contiguous()
    ):
        return None

    total_rows = batch_size * query_width
    num_progs = min(total_rows, _MAX_PERSISTENT_PROGS)
    block_k = min(triton.next_power_of_2(kv_capacity), _MAX_BLOCK_K)
    _fia_visibility_mask_kernel[(num_progs,)](
        lengths_1d,
        out,
        batch_size,
        query_width=query_width,
        kv_capacity=kv_capacity,
        sliding_window=max(0, int(sliding_window)),
        CAUSAL=bool(causal),
        BLOCK_K=block_k,
        NUM_PROGS=num_progs,
    )
    return out
