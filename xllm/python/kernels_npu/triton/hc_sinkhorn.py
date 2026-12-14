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

"""Fused Triton HyperConnection Sinkhorn and pre-mix kernels for Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .utils import get_vectorcore_num

_DEFAULT_VECTORCORES = 48


@triton.jit
def _hc_split_sinkhorn_2d_kernel(
    mixes_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    num_tokens,
    sinkhorn_iters,
    EPS: tl.constexpr,
    HC: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    s0 = tl.load(scale_ptr + 0).to(tl.float32)
    s1 = tl.load(scale_ptr + 1).to(tl.float32)
    s2 = tl.load(scale_ptr + 2).to(tl.float32)

    hc_offs = tl.arange(0, HC)
    b_pre = tl.load(base_ptr + hc_offs).to(tl.float32)
    b_post = tl.load(base_ptr + HC + hc_offs).to(tl.float32)

    r_offs = tl.arange(0, HC)[:, None]
    c_offs = tl.arange(0, HC)[None, :]
    mat_offs = r_offs * HC + c_offs
    b_comb = tl.load(base_ptr + 2 * HC + mat_offs).to(tl.float32)

    stride_m = 2 * HC + HC * HC
    stride_c = HC * HC

    for t in range(pid, num_tokens, num_progs):
        m_base = t * stride_m
        m_pre = tl.load(mixes_ptr + m_base + hc_offs).to(tl.float32)
        m_post = tl.load(mixes_ptr + m_base + HC + hc_offs).to(tl.float32)
        pre = tl.sigmoid(m_pre * s0 + b_pre) + EPS
        post = 2.0 * tl.sigmoid(m_post * s1 + b_post)
        tl.store(pre_ptr + t * HC + hc_offs, pre)
        tl.store(post_ptr + t * HC + hc_offs, post)

        m_comb = tl.load(mixes_ptr + m_base + 2 * HC + mat_offs).to(tl.float32)
        comb = m_comb * s2 + b_comb
        row_max = tl.max(comb, axis=1)[:, None]
        exp_c = tl.exp(comb - row_max)
        comb = exp_c / tl.sum(exp_c, axis=1)[:, None] + EPS
        comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
        for _ in range(sinkhorn_iters - 1):
            comb = comb / (tl.sum(comb, axis=1)[:, None] + EPS)
            comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
        tl.store(comb_ptr + t * stride_c + mat_offs, comb)


@triton.jit
def _hc_pre_4stream_kernel(
    x_ptr,
    pre_ptr,
    out_ptr,
    num_tokens,
    hidden_size,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < hidden_size

    p_base = pid_t * 4
    w0 = tl.load(pre_ptr + p_base + 0).to(tl.float32)
    w1 = tl.load(pre_ptr + p_base + 1).to(tl.float32)
    w2 = tl.load(pre_ptr + p_base + 2).to(tl.float32)
    w3 = tl.load(pre_ptr + p_base + 3).to(tl.float32)

    x_base = pid_t * (4 * hidden_size)
    x0 = tl.load(x_ptr + x_base + 0 * hidden_size + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + x_base + 1 * hidden_size + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + x_base + 2 * hidden_size + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    x3 = tl.load(x_ptr + x_base + 3 * hidden_size + h_offs, mask=h_mask, other=0.0).to(tl.float32)

    acc = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3
    tl.store(out_ptr + pid_t * hidden_size + h_offs, acc.to(out_ptr.dtype.element_ty), mask=h_mask)


def hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split HyperConnection projections and run fused FP32 Sinkhorn normalization."""
    num_tokens = mixes.shape[0]
    pre = torch.empty((num_tokens, hc_mult), dtype=torch.float32, device=mixes.device)
    post = torch.empty((num_tokens, hc_mult), dtype=torch.float32, device=mixes.device)
    comb = torch.empty((num_tokens, hc_mult, hc_mult), dtype=torch.float32, device=mixes.device)
    num_cores = get_vectorcore_num()
    if num_cores <= 0:
        num_cores = _DEFAULT_VECTORCORES
    grid = (min(num_tokens, num_cores),)
    _hc_split_sinkhorn_2d_kernel[grid](
        mixes.contiguous(),
        hc_scale.contiguous(),
        hc_base.contiguous(),
        pre,
        post,
        comb,
        num_tokens,
        sinkhorn_iters,
        EPS=eps,
        HC=hc_mult,
    )
    return pre, post, comb


def hc_pre_4stream(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Weighted 4-stream FP32 reduction without materializing an FP32 hidden copy."""
    num_tokens, _, hidden_size = x.shape
    out = torch.empty((num_tokens, hidden_size), dtype=x.dtype, device=x.device)
    block_h = 1024 if num_tokens <= 16 else 2048
    grid = (num_tokens, triton.cdiv(hidden_size, block_h))
    _hc_pre_4stream_kernel[grid](
        x.contiguous(),
        pre_mix.contiguous(),
        out,
        num_tokens,
        hidden_size,
        BLOCK_H=block_h,
    )
    return out
