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
"""Fused Ascend Triton 4-output YaRN RoPE gather for DeepSeek-V3.2 / GLM-5.2.

Replaces ``gather_half_rope_cos_sin`` (``index_select`` + two contiguous slices)
plus ``_expand_interleave_rope_cos_sin`` (two ``torch.cat`` calls) in
``DeepseekYarnRotaryEmbedding.forward`` with a single persistent 48-core Triton
launch that reads ``cos_sin_cache[positions]`` once and writes ``(half_cos,
half_sin, cos, sin)`` directly. Gated to ``in_acl_graph()`` and
``num_tokens <= 1024`` so eager and large prefill batches incur zero regression.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from xllm.python.model_executor.forward_context import in_acl_graph

_NPU_NUM_VECTOR_CORES = 48
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_GRAPH_MAX_TOKENS = 1024


@triton.jit(do_not_specialize=["num_tokens"])
def _gather_yarn_rope_4out_kernel(
    cache_ptr,
    pos_ptr,
    hcos_ptr,
    hsin_ptr,
    fcos_ptr,
    fsin_ptr,
    num_tokens,
    HALF_D: tl.constexpr,
    FULL_D: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    d_offs = tl.arange(0, HALF_D)
    rows_per_core = (num_tokens + nprogs - 1) // nprogs
    start = pid * rows_per_core
    end = tl.minimum(start + rows_per_core, num_tokens)

    row = start
    while row < end:
        row64 = row.to(tl.int64)
        p64 = tl.load(pos_ptr + row64).to(tl.int64)
        src_base = p64 * FULL_D
        hc = tl.load(cache_ptr + src_base + d_offs)
        hs = tl.load(cache_ptr + src_base + HALF_D + d_offs)

        h_base = row64 * HALF_D
        f_base = row64 * FULL_D
        tl.store(hcos_ptr + h_base + d_offs, hc)
        tl.store(hsin_ptr + h_base + d_offs, hs)
        tl.store(fcos_ptr + f_base + d_offs, hc)
        tl.store(fcos_ptr + f_base + HALF_D + d_offs, hc)
        tl.store(fsin_ptr + f_base + d_offs, hs)
        tl.store(fsin_ptr + f_base + HALF_D + d_offs, hs)
        row += 1


def triton_gather_yarn_rope_cos_sin(
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    force: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Gather ``(half_cos, half_sin, cos, sin)`` in a single NPU Triton launch.

    Returns ``None`` when ineligible so the caller falls back to PyTorch.
    """
    if not force and not in_acl_graph():
        return None
    device = cos_sin_cache.device
    if (
        device.type != "npu"
        or positions.device != device
        or cos_sin_cache.ndim != 2
        or not cos_sin_cache.is_contiguous()
        or cos_sin_cache.dtype not in _SUPPORTED_DTYPES
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        return None
    full_d = int(cos_sin_cache.shape[-1])
    half_d = full_d // 2
    if full_d <= 0 or full_d % 2 != 0 or (half_d & (half_d - 1)) != 0 or half_d > 512:
        return None

    pos_1d = positions.reshape(-1)
    num_tokens = int(pos_1d.numel())
    if num_tokens == 0:
        dt = cos_sin_cache.dtype
        return (
            torch.empty((0, half_d), dtype=dt, device=device),
            torch.empty((0, half_d), dtype=dt, device=device),
            torch.empty((0, 1, 1, full_d), dtype=dt, device=device),
            torch.empty((0, 1, 1, full_d), dtype=dt, device=device),
        )
    if not force and num_tokens > _GRAPH_MAX_TOKENS:
        return None

    pos_c = pos_1d.contiguous()
    dt = cos_sin_cache.dtype
    hcos = torch.empty((num_tokens, half_d), dtype=dt, device=device)
    hsin = torch.empty((num_tokens, half_d), dtype=dt, device=device)
    fcos = torch.empty((num_tokens, 1, 1, full_d), dtype=dt, device=device)
    fsin = torch.empty((num_tokens, 1, 1, full_d), dtype=dt, device=device)
    grid = (min(_NPU_NUM_VECTOR_CORES, num_tokens),)
    _gather_yarn_rope_4out_kernel[grid](
        cos_sin_cache,
        pos_c,
        hcos,
        hsin,
        fcos,
        fsin,
        num_tokens,
        HALF_D=half_d,
        FULL_D=full_d,
    )
    return hcos, hsin, fcos, fsin
