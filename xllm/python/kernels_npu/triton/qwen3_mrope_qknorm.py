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

"""Fused Ascend Triton QKV split + per-head QK-RMSNorm + interleaved mRoPE kernel."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MAX_HEADS = 64


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@triton.jit
def _qwen3_qkv_qknorm_mrope_2d_kernel(
    qkv_ptr,
    qw_ptr,
    kw_ptr,
    pos_ptr,
    cache_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    num_tokens,
    q_eps,
    k_eps,
    s1_limit,
    s2_limit,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
    BLOCK_HK: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    qkv_stride: tl.constexpr = (HQ + 2 * HK) * D
    q_stride: tl.constexpr = HQ * D
    kv_stride: tl.constexpr = HK * D

    h_offs = tl.arange(0, HALF_D)
    d_offs = tl.arange(0, D)
    hq_idx = tl.arange(0, BLOCK_HQ)[:, None]
    hk_idx = tl.arange(0, BLOCK_HK)[:, None]
    hq_mask = hq_idx < HQ
    hk_mask = hk_idx < HK

    is_h = ((h_offs % 3) == 1) & (h_offs < s1_limit)
    is_w = ((h_offs % 3) == 2) & (h_offs < s2_limit)

    qw1 = tl.load(qw_ptr + h_offs).to(tl.float32)[None, :]
    qw2 = tl.load(qw_ptr + HALF_D + h_offs).to(tl.float32)[None, :]
    kw1 = tl.load(kw_ptr + h_offs).to(tl.float32)[None, :]
    kw2 = tl.load(kw_ptr + HALF_D + h_offs).to(tl.float32)[None, :]

    q_off1 = hq_idx * D + h_offs[None, :]
    q_off2 = q_off1 + HALF_D
    k_off1 = hk_idx * D + h_offs[None, :]
    k_off2 = k_off1 + HALF_D
    v_off = hk_idx * D + d_offs[None, :]

    t = pid
    while t < num_tokens:
        t_i64 = t.to(tl.int64)
        # Gather interleaved 3D mRoPE cos/sin once per token and reuse across all Q/K heads.
        pt = tl.load(pos_ptr + t_i64).to(tl.int64)
        ph = tl.load(pos_ptr + num_tokens + t_i64).to(tl.int64)
        pw = tl.load(pos_ptr + 2 * num_tokens + t_i64).to(tl.int64)

        ct = tl.load(cache_ptr + pt * D + h_offs)
        ch = tl.load(cache_ptr + ph * D + h_offs)
        cw = tl.load(cache_ptr + pw * D + h_offs)
        cos_v = tl.where(is_h, ch, tl.where(is_w, cw, ct)).to(tl.float32)[None, :]

        st = tl.load(cache_ptr + pt * D + HALF_D + h_offs)
        sh = tl.load(cache_ptr + ph * D + HALF_D + h_offs)
        sw = tl.load(cache_ptr + pw * D + HALF_D + h_offs)
        sin_v = tl.where(is_h, sh, tl.where(is_w, sw, st)).to(tl.float32)[None, :]

        in_base = qkv_ptr + t_i64 * qkv_stride

        # Q heads: fused slice + per-head RMSNorm + half-rotation mRoPE.
        qx1 = tl.load(in_base + q_off1, mask=hq_mask, other=0.0).to(tl.float32)
        qx2 = tl.load(in_base + q_off2, mask=hq_mask, other=0.0).to(tl.float32)
        q_var = (tl.sum(qx1 * qx1, axis=1) + tl.sum(qx2 * qx2, axis=1)) / D
        q_rstd = tl.rsqrt(q_var + q_eps)[:, None]
        qn1 = qx1 * q_rstd * qw1
        qn2 = qx2 * q_rstd * qw2
        qo1 = qn1 * cos_v - qn2 * sin_v
        qo2 = qn2 * cos_v + qn1 * sin_v
        q_base = q_out_ptr + t_i64 * q_stride
        tl.store(q_base + q_off1, qo1.to(q_out_ptr.dtype.element_ty), mask=hq_mask)
        tl.store(q_base + q_off2, qo2.to(q_out_ptr.dtype.element_ty), mask=hq_mask)

        # K heads: fused slice + per-head RMSNorm + half-rotation mRoPE.
        k_in = in_base + HQ * D
        kx1 = tl.load(k_in + k_off1, mask=hk_mask, other=0.0).to(tl.float32)
        kx2 = tl.load(k_in + k_off2, mask=hk_mask, other=0.0).to(tl.float32)
        k_var = (tl.sum(kx1 * kx1, axis=1) + tl.sum(kx2 * kx2, axis=1)) / D
        k_rstd = tl.rsqrt(k_var + k_eps)[:, None]
        kn1 = kx1 * k_rstd * kw1
        kn2 = kx2 * k_rstd * kw2
        ko1 = kn1 * cos_v - kn2 * sin_v
        ko2 = kn2 * cos_v + kn1 * sin_v
        k_base = k_out_ptr + t_i64 * kv_stride
        tl.store(k_base + k_off1, ko1.to(k_out_ptr.dtype.element_ty), mask=hk_mask)
        tl.store(k_base + k_off2, ko2.to(k_out_ptr.dtype.element_ty), mask=hk_mask)

        # V heads: contiguous extraction into attention input buffer.
        v_in = in_base + (HQ + HK) * D
        vv = tl.load(v_in + v_off, mask=hk_mask, other=0.0)
        tl.store(v_out_ptr + t_i64 * kv_stride + v_off, vv, mask=hk_mask)
        t += num_progs


def triton_qwen3_qkv_qknorm_mrope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    mrope_section: Sequence[int],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_eps: float,
    k_eps: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fuse QKV split, per-head Q/K RMSNorm, and interleaved 3D mRoPE into 1 kernel.

    Returns contiguous ``(q, k, v)`` of shapes ``[T, num_heads*D]``,
    ``[T, num_kv_heads*D]``, ``[T, num_kv_heads*D]``, or ``None`` to fall back.
    """
    device = qkv.device
    if (
        device.type != "npu"
        or q_weight.device != device
        or k_weight.device != device
        or positions.device != device
        or cos_sin_cache.device != device
    ):
        return None
    if (
        qkv.ndim != 2
        or positions.ndim != 2
        or positions.shape[0] != 3
        or cos_sin_cache.ndim != 2
        or len(mrope_section) != 3
    ):
        return None
    if (
        qkv.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or q_weight.dtype != qkv.dtype
        or k_weight.dtype != qkv.dtype
        or cos_sin_cache.dtype != qkv.dtype
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        return None
    num_tokens = qkv.shape[0]
    if num_tokens == 0 or positions.shape[1] != num_tokens:
        return None
    half_dim = head_dim // 2
    if (
        head_dim <= 0
        or head_dim % 2 != 0
        or not _is_power_of_two(head_dim)
        or head_dim > 256
        or num_heads <= 0
        or num_kv_heads <= 0
        or num_heads > _MAX_HEADS
        or num_kv_heads > _MAX_HEADS
        or cos_sin_cache.shape[1] != head_dim
        or qkv.shape[1] != (num_heads + 2 * num_kv_heads) * head_dim
        or q_weight.shape != (head_dim,)
        or k_weight.shape != (head_dim,)
    ):
        return None
    s0, s1, s2 = int(mrope_section[0]), int(mrope_section[1]), int(mrope_section[2])
    if s0 < 0 or s1 < 0 or s2 < 0 or (s0 + s1 + s2) != half_dim:
        return None
    if not (
        qkv.is_contiguous()
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and positions.is_contiguous()
        and cos_sin_cache.is_contiguous()
    ):
        return None

    q_out = torch.empty((num_tokens, num_heads * head_dim), dtype=qkv.dtype, device=device)
    k_out = torch.empty((num_tokens, num_kv_heads * head_dim), dtype=qkv.dtype, device=device)
    v_out = torch.empty((num_tokens, num_kv_heads * head_dim), dtype=qkv.dtype, device=device)
    block_hq = triton.next_power_of_2(num_heads)
    block_hk = triton.next_power_of_2(num_kv_heads)
    grid = (min(_NUM_VECTOR_CORES, num_tokens),)
    _qwen3_qkv_qknorm_mrope_2d_kernel[grid](
        qkv,
        q_weight,
        k_weight,
        positions,
        cos_sin_cache,
        q_out,
        k_out,
        v_out,
        num_tokens,
        q_eps,
        q_eps if k_eps is None else k_eps,
        s1 * 3,
        s2 * 3,
        HQ=num_heads,
        HK=num_kv_heads,
        BLOCK_HQ=block_hq,
        BLOCK_HK=block_hk,
        D=head_dim,
        HALF_D=half_dim,
    )
    return q_out, k_out, v_out
