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
"""Fused Ascend Triton kernel to pack DeepSeek-V4 prefill KV into PA_ND blocks."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_PERSISTENT_PROGS = 48
_MAX_BLOCK_D = 2048


@triton.jit
def _pack_prefill_pa_nd_kv_kernel(
    kv_ptr,
    src_map_ptr,
    out_ptr,
    total_rows,
    row_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    d_tiles = tl.cdiv(row_dim, BLOCK_D)
    total_tiles = total_rows * d_tiles
    for tid in range(pid, total_tiles, num_progs):
        r = tid // d_tiles
        dt = tid % d_tiles
        d_offs = dt * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = d_offs < row_dim
        src = tl.load(src_map_ptr + r).to(tl.int64)
        if src >= 0:
            v = tl.load(kv_ptr + src * row_dim + d_offs, mask=mask)
            tl.store(out_ptr + r * row_dim + d_offs, v, mask=mask)
        else:
            zeros = tl.zeros((BLOCK_D,), dtype=out_ptr.dtype.element_ty)
            tl.store(out_ptr + r * row_dim + d_offs, zeros, mask=mask)


def supports_triton_pack_prefill_pa_nd_kv(kv: torch.Tensor, src_map: torch.Tensor) -> bool:
    """Return whether the single-launch Triton PA_ND KV packer supports this input."""
    return (
        kv.device.type == "npu"
        and src_map.device == kv.device
        and kv.ndim == 3
        and kv.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and src_map.dtype in (torch.int32, torch.int64)
        and src_map.numel() > 0
        and kv.size(1) * kv.size(2) > 0
    )


def triton_pack_prefill_pa_nd_kv(
    kv: torch.Tensor,
    src_map: torch.Tensor,
    total_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Pack ragged prefill KV into PA_ND [total_blocks + 1, block_size, H, D] in one pass."""
    h, d = int(kv.size(1)), int(kv.size(2))
    row_dim = h * d
    packed_kv = torch.empty(
        total_blocks + 1,
        block_size,
        h,
        d,
        dtype=kv.dtype,
        device=kv.device,
    )
    total_rows = (total_blocks + 1) * block_size
    block_d = min(triton.next_power_of_2(row_dim), _MAX_BLOCK_D)
    d_tiles = triton.cdiv(row_dim, block_d)
    grid = (min(total_rows * d_tiles, _MAX_PERSISTENT_PROGS),)
    _pack_prefill_pa_nd_kv_kernel[grid](
        kv.contiguous().view(-1, row_dim),
        src_map.contiguous(),
        packed_kv.view(total_rows, row_dim),
        total_rows,
        row_dim=row_dim,
        BLOCK_D=block_d,
    )
    return packed_kv
