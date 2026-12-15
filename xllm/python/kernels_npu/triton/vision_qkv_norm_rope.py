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

"""Fused NPU Triton kernel for GLM-5.3-VL VisionAttention QKV split + QK-RMSNorm + RoPE + BHSD transpose."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_BLOCK_S = 64


@triton.jit(do_not_specialize=["seq_len"])
def _vision_qkv_norm_rope_bhsd_kernel(
    qkv_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    seq_len,
    eps: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    """Split packed [S, 3*H*D] QKV, apply Q/K RMSNorm + Vision RoPE, and write contiguous [1, H, S, D]."""
    pid = tl.program_id(0)
    s_tiles = (seq_len + BLOCK_S - 1) // BLOCK_S
    total_work = NUM_HEADS * s_tiles
    s_offs = tl.arange(0, BLOCK_S).to(tl.int32)
    half_offs = tl.arange(0, HALF_DIM).to(tl.int32)
    qkv_row_stride: tl.constexpr = 3 * NUM_HEADS * HEAD_DIM
    hd_stride: tl.constexpr = NUM_HEADS * HEAD_DIM

    qw_lo = tl.load(qw_ptr + half_offs).to(tl.float32)[None, :]
    qw_hi = tl.load(qw_ptr + HALF_DIM + half_offs).to(tl.float32)[None, :]
    kw_lo = tl.load(kw_ptr + half_offs).to(tl.float32)[None, :]
    kw_hi = tl.load(kw_ptr + HALF_DIM + half_offs).to(tl.float32)[None, :]

    for work in range(pid, total_work, NUM_PROGRAMS):
        h = work // s_tiles
        st = work % s_tiles
        s_idx = st * BLOCK_S + s_offs
        s_mask = s_idx < seq_len
        s64 = s_idx.to(tl.int64)
        m2d = s_mask[:, None]

        cs_off = s64[:, None] * HEAD_DIM + half_offs[None, :]
        cos_lo = tl.load(cos_ptr + cs_off, mask=m2d, other=0.0).to(tl.float32)
        cos_hi = tl.load(cos_ptr + cs_off + HALF_DIM, mask=m2d, other=0.0).to(tl.float32)
        sin_lo = tl.load(sin_ptr + cs_off, mask=m2d, other=0.0).to(tl.float32)
        sin_hi = tl.load(sin_ptr + cs_off + HALF_DIM, mask=m2d, other=0.0).to(tl.float32)

        in_base = s64[:, None] * qkv_row_stride + h * HEAD_DIM + half_offs[None, :]
        out_base = h.to(tl.int64) * seq_len * HEAD_DIM + s64[:, None] * HEAD_DIM + half_offs[None, :]

        # Q: VisionRMSNorm -> weight -> FP32 RoPE -> [1, H, S, D]
        q_lo = tl.load(qkv_ptr + in_base, mask=m2d, other=0.0).to(tl.float32)
        q_hi = tl.load(qkv_ptr + in_base + HALF_DIM, mask=m2d, other=0.0).to(tl.float32)
        q_rstd = tl.rsqrt(tl.sum(q_lo * q_lo + q_hi * q_hi, axis=1) / HEAD_DIM + eps)[:, None]
        qn_lo = (
            ((q_lo * q_rstd).to(q_out_ptr.dtype.element_ty).to(tl.float32) * qw_lo)
            .to(q_out_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        qn_hi = (
            ((q_hi * q_rstd).to(q_out_ptr.dtype.element_ty).to(tl.float32) * qw_hi)
            .to(q_out_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        tl.store(q_out_ptr + out_base, (qn_lo * cos_lo - qn_hi * sin_lo).to(q_out_ptr.dtype.element_ty), mask=m2d)
        tl.store(
            q_out_ptr + out_base + HALF_DIM,
            (qn_hi * cos_hi + qn_lo * sin_hi).to(q_out_ptr.dtype.element_ty),
            mask=m2d,
        )

        # K: VisionRMSNorm -> weight -> FP32 RoPE -> [1, H, S, D]
        k_base = in_base + hd_stride
        k_lo = tl.load(qkv_ptr + k_base, mask=m2d, other=0.0).to(tl.float32)
        k_hi = tl.load(qkv_ptr + k_base + HALF_DIM, mask=m2d, other=0.0).to(tl.float32)
        k_rstd = tl.rsqrt(tl.sum(k_lo * k_lo + k_hi * k_hi, axis=1) / HEAD_DIM + eps)[:, None]
        kn_lo = (
            ((k_lo * k_rstd).to(k_out_ptr.dtype.element_ty).to(tl.float32) * kw_lo)
            .to(k_out_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        kn_hi = (
            ((k_hi * k_rstd).to(k_out_ptr.dtype.element_ty).to(tl.float32) * kw_hi)
            .to(k_out_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        tl.store(k_out_ptr + out_base, (kn_lo * cos_lo - kn_hi * sin_lo).to(k_out_ptr.dtype.element_ty), mask=m2d)
        tl.store(
            k_out_ptr + out_base + HALF_DIM,
            (kn_hi * cos_hi + kn_lo * sin_hi).to(k_out_ptr.dtype.element_ty),
            mask=m2d,
        )

        # V: direct contiguous [1, H, S, D] transpose
        v_base = in_base + 2 * hd_stride
        tl.store(v_out_ptr + out_base, tl.load(qkv_ptr + v_base, mask=m2d, other=0.0), mask=m2d)
        tl.store(v_out_ptr + out_base + HALF_DIM, tl.load(qkv_ptr + v_base + HALF_DIM, mask=m2d, other=0.0), mask=m2d)


def can_use_triton_vision_qkv_norm_rope(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> bool:
    """Check whether inputs satisfy the fused NPU Triton vision QKV+QKNorm+RoPE+BHSD contract."""
    return (
        qkv.device.type == "npu"
        and qkv.dtype in (torch.bfloat16, torch.float16)
        and qkv.ndim == 2
        and qkv.shape[0] > 0
        and num_heads > 0
        and head_dim >= 2
        and (head_dim & (head_dim - 1)) == 0
        and head_dim <= 256
        and qkv.shape[1] == 3 * num_heads * head_dim
        and cos.shape == (qkv.shape[0], head_dim)
        and sin.shape == (qkv.shape[0], head_dim)
    )


def fused_vision_qkv_norm_rope_bhsd(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return contiguous [1, H, S, D] Q, K, V tensors ready for SDPA in one Triton launch."""
    seq_len = qkv.shape[0]
    device = qkv.device
    dtype = qkv.dtype
    q_out = torch.empty((1, num_heads, seq_len, head_dim), dtype=dtype, device=device)
    k_out = torch.empty((1, num_heads, seq_len, head_dim), dtype=dtype, device=device)
    v_out = torch.empty((1, num_heads, seq_len, head_dim), dtype=dtype, device=device)
    s_tiles = triton.cdiv(seq_len, _BLOCK_S)
    grid = (min(_NUM_VECTOR_CORES, num_heads * s_tiles),)
    _vision_qkv_norm_rope_bhsd_kernel[grid](
        qkv.contiguous(),
        q_weight.contiguous(),
        k_weight.contiguous(),
        cos.contiguous(),
        sin.contiguous(),
        q_out,
        k_out,
        v_out,
        seq_len,
        eps=eps,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        HALF_DIM=head_dim // 2,
        BLOCK_S=_BLOCK_S,
        NUM_PROGRAMS=_NUM_VECTOR_CORES,
    )
    return q_out, k_out, v_out
