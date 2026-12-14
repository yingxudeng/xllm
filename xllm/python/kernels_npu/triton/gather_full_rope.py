# Copyright 2026 The xLLM Authors. All Rights Reserved.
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
"""Fused Ascend Triton kernel to gather and duplicate half-width RoPE cos/sin tables."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_PERSISTENT_PROGS = 48


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _in_npu_graph_capture() -> bool:
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None:
        return False
    fn = getattr(npu_mod, "is_current_stream_capturing", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:
        return False


@triton.jit
def _gather_full_rope_cos_sin_kernel(
    cache_ptr,
    pos_ptr,
    cos_ptr,
    sin_ptr,
    n_tokens,
    head_dim: tl.constexpr,
    half_dim: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_tb = tl.cdiv(n_tokens, BLOCK_T)
    h_offs = tl.arange(0, half_dim)
    for tb in range(pid, num_tb, num_progs):
        t_offs = tb * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_offs < n_tokens
        pos = tl.load(pos_ptr + t_offs, mask=t_mask, other=0).to(tl.int64)
        c_src = pos[:, None] * head_dim + h_offs[None, :]
        s_src = c_src + half_dim
        m2d = t_mask[:, None]
        c = tl.load(cache_ptr + c_src, mask=m2d, other=0.0)
        s = tl.load(cache_ptr + s_src, mask=m2d, other=0.0)
        dst0 = t_offs[:, None] * head_dim + h_offs[None, :]
        dst1 = dst0 + half_dim
        tl.store(cos_ptr + dst0, c, mask=m2d)
        tl.store(cos_ptr + dst1, c, mask=m2d)
        tl.store(sin_ptr + dst0, s, mask=m2d)
        tl.store(sin_ptr + dst1, s, mask=m2d)


def supports_triton_gather_full_rope(
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> bool:
    """Return whether the ACLGraph-gated Triton full-RoPE gather kernel applies."""
    if not _in_npu_graph_capture():
        return False
    if (
        cos_sin_cache.device.type != "npu"
        or positions.device != cos_sin_cache.device
        or cos_sin_cache.ndim != 2
        or positions.ndim != 1
        or positions.numel() == 0
        or positions.dtype not in (torch.int32, torch.int64)
        or cos_sin_cache.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return False
    head_dim = int(cos_sin_cache.size(1))
    return head_dim >= 2 and head_dim % 2 == 0 and _is_power_of_two(head_dim // 2) and head_dim <= 512


def triton_gather_full_rope(
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather half-width cos/sin rows and emit duplicated ``[1, T, 1, head_dim]`` tables."""
    cache_c = cos_sin_cache.contiguous()
    pos_c = positions.contiguous()
    n_tokens = int(pos_c.size(0))
    head_dim = int(cache_c.size(1))
    cos = torch.empty((1, n_tokens, 1, head_dim), dtype=cache_c.dtype, device=cache_c.device)
    sin = torch.empty((1, n_tokens, 1, head_dim), dtype=cache_c.dtype, device=cache_c.device)
    block_t = 1 if n_tokens <= 4 else (8 if n_tokens <= 64 else 32)
    grid = (min(triton.cdiv(n_tokens, block_t), _MAX_PERSISTENT_PROGS),)
    _gather_full_rope_cos_sin_kernel[grid](
        cache_c,
        pos_c,
        cos,
        sin,
        n_tokens,
        head_dim=head_dim,
        half_dim=head_dim // 2,
        BLOCK_T=block_t,
    )
    return cos, sin
