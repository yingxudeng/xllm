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
"""Fused Ascend Triton unpad-gather kernel for Qwen3.5 GDN speculative verify.

Replaces ``torch.cat((output, zeros_like(output[:1])), dim=0).index_select(0,
packed_to_dense)`` at the tail of ``NpuQwen3_5GatedDeltaNet._verify`` (48 GDN
layers per step) with a single 48-VectorCore persistent kernel that gathers
in-bounds rows and zero-fills sentinel rows directly, eliminating the zero-row
allocation and full-tensor ``torch.cat`` copy under ACL/NPU graph capture.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from xllm.python.model_executor.forward_context import in_acl_graph

_NPU_NUM_VECTOR_CORES = 48
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit(do_not_specialize=["num_out", "num_src", "width"])
def _gdn_verify_unpad_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    num_out,
    num_src,
    width,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    tiles_per_row = tl.cdiv(width, BLOCK_W)
    total_tiles = num_out * tiles_per_row
    w_offs = tl.arange(0, BLOCK_W)
    w64 = width.to(tl.int64)
    n_src64 = num_src.to(tl.int64)

    task = pid
    while task < total_tiles:
        row = task // tiles_per_row
        tile = task - row * tiles_per_row
        col = tile * BLOCK_W + w_offs
        mask = col < width
        src_row = tl.load(idx_ptr + row).to(tl.int64)
        dst_base = row.to(tl.int64) * w64
        if src_row >= 0 and src_row < n_src64:
            val = tl.load(src_ptr + src_row * w64 + col, mask=mask, other=0)
        else:
            val = tl.zeros((BLOCK_W,), dtype=out_ptr.dtype.element_ty)
        tl.store(out_ptr + dst_base + col, val, mask=mask)
        task += nprogs


def triton_gdn_verify_unpad(
    output: torch.Tensor,
    packed_to_dense: torch.Tensor,
    *,
    force: bool = False,
) -> torch.Tensor | None:
    """Gather packed verify output rows with out-of-range sentinel zero-fill.

    Returns the compacted ``[num_out, width]`` tensor when the fused NPU path
    applies, or ``None`` so the caller falls back to PyTorch.
    """
    if not force and not in_acl_graph():
        return None
    device = output.device
    if (
        device.type != "npu"
        or packed_to_dense.device != device
        or output.ndim != 2
        or packed_to_dense.ndim != 1
        or not output.is_contiguous()
        or not packed_to_dense.is_contiguous()
        or output.dtype not in _SUPPORTED_DTYPES
        or packed_to_dense.dtype not in (torch.int32, torch.int64)
    ):
        return None
    num_src, width = output.shape
    num_out = packed_to_dense.numel()
    if num_out == 0 or width == 0:
        return torch.empty((num_out, width), dtype=output.dtype, device=device)

    out = torch.empty((num_out, width), dtype=output.dtype, device=device)
    block_w = 2048 if width >= 2048 else (1024 if width >= 1024 else 512)
    tiles = num_out * ((width + block_w - 1) // block_w)
    grid = (min(_NPU_NUM_VECTOR_CORES, tiles),)
    _gdn_verify_unpad_kernel[grid](
        output,
        packed_to_dense,
        out,
        num_out,
        num_src,
        width,
        BLOCK_W=block_w,
    )
    return out
