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

"""Fused Ascend Triton masked Conv+SSM state gather kernel for KDA layers."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_BLOCK_I32 = 4096
# In Eager mode, activate once combined gathered bytes exceed 32 MB (B>=32 on
# GLM-5.3-Flash); under NPUGraph capture/replay, activate for all batch sizes.
_MIN_EAGER_BYTES = 32_000_000


def _in_npu_graph_capture() -> bool:
    npu = getattr(torch, "npu", None)
    if npu is None:
        return False
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    return bool(is_capturing is not None and is_capturing())


@triton.jit
def _kda_masked_conv_ssm_gather_i32_kernel(
    conv_cache_ptr,
    conv_idx_ptr,
    ssm_cache_ptr,
    ssm_idx_ptr,
    has_init_ptr,
    conv_out_ptr,
    ssm_out_ptr,
    num_seqs,
    conv_row_i32,
    ssm_row_i32,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    conv_chunks = tl.cdiv(conv_row_i32, BLOCK_W)
    ssm_chunks = tl.cdiv(ssm_row_i32, BLOCK_W)
    chunks_per_seq = conv_chunks + ssm_chunks
    total_chunks = num_seqs * chunks_per_seq
    chunk = pid
    while chunk < total_chunks:
        seq = chunk // chunks_per_seq
        local_c = chunk - seq * chunks_per_seq
        keep = tl.load(has_init_ptr + seq) != 0
        if local_c < conv_chunks:
            offs = local_c * BLOCK_W + tl.arange(0, BLOCK_W)
            mask = offs < conv_row_i32
            src_row = tl.load(conv_idx_ptr + seq).to(tl.int64)
            vals = tl.load(conv_cache_ptr + src_row * conv_row_i32 + offs, mask=mask & keep, other=0)
            tl.store(conv_out_ptr + seq * conv_row_i32 + offs, vals, mask=mask)
        else:
            sc = local_c - conv_chunks
            offs = sc * BLOCK_W + tl.arange(0, BLOCK_W)
            mask = offs < ssm_row_i32
            src_row = tl.load(ssm_idx_ptr + seq).to(tl.int64)
            vals = tl.load(ssm_cache_ptr + src_row * ssm_row_i32 + offs, mask=mask & keep, other=0)
            tl.store(ssm_out_ptr + seq * ssm_row_i32 + offs, vals, mask=mask)
        chunk += num_progs


def triton_kda_masked_state_gather(
    conv_cache: torch.Tensor,
    conv_read_idx: torch.Tensor,
    ssm_cache: torch.Tensor,
    ssm_read_idx: torch.Tensor,
    has_initial_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse Conv+SSM index_select and ~has_initial_state zeroing into one launch.

    Returns ``(conv_state, ssm_state)`` when the fused NPU Triton path applies,
    or ``None`` to fall back to the standard PyTorch path.
    """
    device = conv_cache.device
    if (
        device.type != "npu"
        or ssm_cache.device != device
        or conv_read_idx.device != device
        or ssm_read_idx.device != device
        or has_initial_state.device != device
    ):
        return None
    if (
        conv_read_idx.ndim != 1
        or ssm_read_idx.ndim != 1
        or has_initial_state.ndim != 1
        or conv_read_idx.dtype not in (torch.int32, torch.int64)
        or ssm_read_idx.dtype not in (torch.int32, torch.int64)
        or has_initial_state.dtype not in (torch.bool, torch.int8, torch.uint8, torch.int32, torch.int64)
    ):
        return None
    num_seqs = conv_read_idx.numel()
    if num_seqs == 0 or ssm_read_idx.numel() != num_seqs or has_initial_state.numel() != num_seqs:
        return None
    if not (
        conv_cache.is_contiguous()
        and ssm_cache.is_contiguous()
        and conv_read_idx.is_contiguous()
        and ssm_read_idx.is_contiguous()
        and has_initial_state.is_contiguous()
    ):
        return None
    if conv_cache.ndim < 2 or ssm_cache.ndim < 2:
        return None

    conv_row_bytes = conv_cache[0].numel() * conv_cache.element_size()
    ssm_row_bytes = ssm_cache[0].numel() * ssm_cache.element_size()
    if conv_row_bytes == 0 or ssm_row_bytes == 0 or conv_row_bytes % 4 != 0 or ssm_row_bytes % 4 != 0:
        return None

    total_bytes = num_seqs * (conv_row_bytes + ssm_row_bytes)
    if not _in_npu_graph_capture() and total_bytes < _MIN_EAGER_BYTES:
        return None

    conv_out = torch.empty((num_seqs, *conv_cache.shape[1:]), dtype=conv_cache.dtype, device=device)
    ssm_out = torch.empty((num_seqs, *ssm_cache.shape[1:]), dtype=ssm_cache.dtype, device=device)
    conv_row_i32 = conv_row_bytes // 4
    ssm_row_i32 = ssm_row_bytes // 4
    total_chunks = num_seqs * (triton.cdiv(conv_row_i32, _BLOCK_I32) + triton.cdiv(ssm_row_i32, _BLOCK_I32))
    grid = (min(_NUM_VECTOR_CORES, total_chunks),)
    _kda_masked_conv_ssm_gather_i32_kernel[grid](
        conv_cache.view(-1).view(torch.int32),
        conv_read_idx,
        ssm_cache.view(-1).view(torch.int32),
        ssm_read_idx,
        has_initial_state,
        conv_out.view(-1).view(torch.int32),
        ssm_out.view(-1).view(torch.int32),
        num_seqs,
        conv_row_i32,
        ssm_row_i32,
        BLOCK_W=_BLOCK_I32,
    )
    return conv_out, ssm_out
