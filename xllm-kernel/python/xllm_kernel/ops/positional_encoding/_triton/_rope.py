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

"""NPU Triton implementation of split QKV, RMSNorm, and RoPE."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import extract_slice, get_element, insert_slice

from xllm_kernel.ops._tilelang import VECTOR_CORES


@triton.jit(do_not_specialize=["batch_size"])
def _split_qkv_rmsnorm_rope_kernel(
    input_gm_ptr,
    q_gm_ptr,
    k_gm_ptr,
    v_gm_ptr,
    q_weight_ptr,
    k_weight_ptr,
    batch_size,
    q_hidden_size: tl.constexpr,
    kv_hidden_size: tl.constexpr,
    total_hidden_size: tl.constexpr,
    eps: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    num_vectorcore: tl.constexpr,
    batch_size_per_iter_per_vec: tl.constexpr,
    qk_head_nums_per_iter_per_vec: tl.constexpr,
    q_head_num: tl.constexpr,
    kv_head_num: tl.constexpr,
    qk_head_num_sum: tl.constexpr,
    v_batch_size_per_iter_per_vec: tl.constexpr,
    positions_gm_ptr,
    cos_sin_cache_gm_ptr,
):
    row_pid = tl.program_id(0)

    q_weight_values = tl.load(q_weight_ptr + tl.arange(0, HEAD_DIM))
    k_weight_values = tl.load(k_weight_ptr + tl.arange(0, HEAD_DIM))

    batch_size_per_vec = tl.cdiv(batch_size, num_vectorcore)
    iter_num_per_vec = tl.cdiv(batch_size_per_vec, batch_size_per_iter_per_vec)
    v_iter_num_per_vec = tl.cdiv(batch_size_per_vec, v_batch_size_per_iter_per_vec)
    input_batch_offset = row_pid * batch_size_per_vec
    mblk_idx = tl.arange(0, batch_size_per_iter_per_vec) + input_batch_offset
    nblk_idx = tl.arange(0, q_hidden_size + kv_hidden_size)
    nmask = nblk_idx < total_hidden_size

    input_batch_offset_end = min(input_batch_offset + batch_size_per_vec, batch_size)

    pos_indices = input_batch_offset + tl.arange(0, batch_size_per_iter_per_vec)
    output_q_nblk_idx = tl.arange(0, q_hidden_size)
    output_q_nmask = output_q_nblk_idx < q_hidden_size
    output_kv_nblk_idx = tl.arange(0, kv_hidden_size)
    output_kv_nmask = output_kv_nblk_idx < kv_hidden_size
    sin_cos_range = tl.arange(0, ROPE_DIM)
    cos_sin_cache_offset = cos_sin_cache_gm_ptr + sin_cos_range

    for iter in tl.range(iter_num_per_vec):
        pos_offset = iter * batch_size_per_iter_per_vec
        x = tl.load(
            positions_gm_ptr + pos_indices + pos_offset,
            mask=(pos_indices + pos_offset) < input_batch_offset_end,
        )
        mmask = (mblk_idx + pos_offset) < input_batch_offset_end
        mask = (mmask[:, None]) & (nmask[None, :])
        idx = (mblk_idx + pos_offset)[:, None] * total_hidden_size + nblk_idx[None, :]
        values_tmp1 = tl.load(input_gm_ptr + idx, mask=mask).reshape(qk_head_nums_per_iter_per_vec, HEAD_DIM)

        values_tmp3 = tl.zeros((batch_size_per_iter_per_vec, ROPE_DIM), dtype=tl.bfloat16)
        for i in tl.range(batch_size_per_iter_per_vec):
            pos = get_element(x, (i,))
            values_tmp3 = insert_slice(
                values_tmp3.reshape(batch_size_per_iter_per_vec, ROPE_DIM),
                tl.load(pos * ROPE_DIM + cos_sin_cache_offset[:, None]).reshape(1, ROPE_DIM),
                offsets=(i, 0),
                sizes=(1, ROPE_DIM),
                strides=(1, 1),
            )
        values_tmp3 = values_tmp3.reshape(batch_size_per_iter_per_vec, 1, ROPE_DIM)
        cos = extract_slice(
            values_tmp3,
            offsets=(0, 0, 0),
            sizes=(batch_size_per_iter_per_vec, 1, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        sin = extract_slice(
            values_tmp3,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(batch_size_per_iter_per_vec, 1, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )

        normalized_values = values_tmp1.to(tl.float32)
        normalized_values = normalized_values * normalized_values
        normalized_values = tl.sum(normalized_values, axis=1) / HEAD_DIM
        normalized_values = 1 / tl.sqrt(normalized_values + eps).reshape(qk_head_nums_per_iter_per_vec, 1)
        normalized_values = values_tmp1 * normalized_values

        # Q: norm * weight + rope
        normalized_values_tmp = extract_slice(
            normalized_values.reshape(batch_size_per_iter_per_vec, qk_head_num_sum, HEAD_DIM),
            offsets=(0, 0, 0),
            sizes=(batch_size_per_iter_per_vec, q_head_num, HEAD_DIM),
            strides=(1, 1, 1),
        )
        normalized_values_tmp = (normalized_values_tmp * q_weight_values).to(tl.bfloat16)

        values_tmp = tl.zeros((batch_size_per_iter_per_vec, q_head_num, ROPE_DIM), dtype=tl.bfloat16)
        x1 = extract_slice(
            normalized_values_tmp,
            offsets=(0, 0, 0),
            sizes=(batch_size_per_iter_per_vec, q_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        x2 = extract_slice(
            normalized_values_tmp,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(batch_size_per_iter_per_vec, q_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        values_tmp = insert_slice(
            values_tmp,
            x1 * cos - x2 * sin,
            offsets=(0, 0, 0),
            sizes=(batch_size_per_iter_per_vec, q_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        values_tmp = insert_slice(
            values_tmp,
            x2 * cos + x1 * sin,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(batch_size_per_iter_per_vec, q_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        q_output_idx = output_q_nblk_idx[None, :] + (mblk_idx + pos_offset)[:, None] * q_hidden_size
        q_mask = (mmask[:, None]) & (output_q_nmask[None, :])
        tl.store(
            q_gm_ptr + q_output_idx,
            values_tmp.reshape(batch_size_per_iter_per_vec, q_hidden_size),
            mask=q_mask,
        )

        # K: norm * weight + rope
        normalized_values_tmp1 = extract_slice(
            normalized_values.reshape(batch_size_per_iter_per_vec, qk_head_num_sum, HEAD_DIM),
            offsets=(0, q_head_num, 0),
            sizes=(batch_size_per_iter_per_vec, kv_head_num, HEAD_DIM),
            strides=(1, 1, 1),
        )
        normalized_values_tmp1 = (normalized_values_tmp1 * k_weight_values).to(tl.bfloat16)

        values_tmp2 = tl.zeros((batch_size_per_iter_per_vec, kv_head_num, ROPE_DIM), dtype=tl.bfloat16)
        x1 = extract_slice(
            normalized_values_tmp1,
            offsets=(0, 0, 0),
            sizes=(batch_size_per_iter_per_vec, kv_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        x2 = extract_slice(
            normalized_values_tmp1,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(batch_size_per_iter_per_vec, kv_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        values_tmp2 = insert_slice(
            values_tmp2,
            x1 * cos - x2 * sin,
            offsets=(0, 0, 0),
            sizes=(batch_size_per_iter_per_vec, kv_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        values_tmp2 = insert_slice(
            values_tmp2,
            x2 * cos + x1 * sin,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(batch_size_per_iter_per_vec, kv_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        kv_output_idx = output_kv_nblk_idx[None, :] + (mblk_idx + pos_offset)[:, None] * kv_hidden_size
        kv_mask = (mmask[:, None]) & (output_kv_nmask[None, :])
        tl.store(
            k_gm_ptr + kv_output_idx,
            values_tmp2.reshape(batch_size_per_iter_per_vec, kv_hidden_size),
            mask=kv_mask,
        )

    # V: just copy
    mblk_idx = tl.arange(0, v_batch_size_per_iter_per_vec) + input_batch_offset
    nblk_idx = tl.arange(q_hidden_size + kv_hidden_size, total_hidden_size)
    nmask = nblk_idx < total_hidden_size
    out_nblk_idx = tl.arange(0, kv_hidden_size)
    out_nmask = out_nblk_idx < kv_hidden_size

    for _ in tl.range(v_iter_num_per_vec):
        mmask = mblk_idx < input_batch_offset_end
        mask = (mmask[:, None]) & (nmask[None, :])
        idx = mblk_idx[:, None] * total_hidden_size + nblk_idx[None, :]
        values = tl.load(input_gm_ptr + idx, mask=mask)
        out_idx = mblk_idx[:, None] * kv_hidden_size + out_nblk_idx[None, :]
        out_mask = (mmask[:, None]) & (out_nmask[None, :])
        tl.store(v_gm_ptr + out_idx, values, mask=out_mask)
        mblk_idx += v_batch_size_per_iter_per_vec


@triton.jit(do_not_specialize=["batch_size"])
def _split_qkv_rmsnorm_rope_decode_kernel(
    input_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    q_weight_ptr,
    k_weight_ptr,
    positions_ptr,
    cos_sin_ptr,
    batch_size,
    eps: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    Q_HEADS_PAD: tl.constexpr,
    KV_HEADS_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
):
    """Single-token-per-core vectorized split QKV + RMSNorm + RoPE for decode (T <= 48)."""
    t = tl.program_id(0)
    if t >= batch_size:
        return
    t64 = t.to(tl.int64)
    total_hidden: tl.constexpr = (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM
    q_hidden: tl.constexpr = Q_HEADS * HEAD_DIM
    kv_hidden: tl.constexpr = KV_HEADS * HEAD_DIM

    half_offs = tl.arange(0, HALF_DIM)
    qh_offs = tl.arange(0, Q_HEADS_PAD)
    kvh_offs = tl.arange(0, KV_HEADS_PAD)
    qh_mask = (qh_offs < Q_HEADS)[:, None]
    kvh_mask = (kvh_offs < KV_HEADS)[:, None]

    qw_lo = tl.load(q_weight_ptr + half_offs).to(tl.float32)[None, :]
    qw_hi = tl.load(q_weight_ptr + HALF_DIM + half_offs).to(tl.float32)[None, :]
    kw_lo = tl.load(k_weight_ptr + half_offs).to(tl.float32)[None, :]
    kw_hi = tl.load(k_weight_ptr + HALF_DIM + half_offs).to(tl.float32)[None, :]

    pos = tl.load(positions_ptr + t64).to(tl.int64)
    cs_base = cos_sin_ptr + pos * HEAD_DIM
    cos = tl.load(cs_base + half_offs)[None, :]
    sin = tl.load(cs_base + HALF_DIM + half_offs)[None, :]

    in_row = input_ptr + t64 * total_hidden
    q_offs = qh_offs[:, None] * HEAD_DIM + half_offs[None, :]
    qx_lo = tl.load(in_row + q_offs, mask=qh_mask, other=0).to(tl.float32)
    qx_hi = tl.load(in_row + q_offs + HALF_DIM, mask=qh_mask, other=0).to(tl.float32)
    q_rstd = tl.rsqrt(tl.sum(qx_lo * qx_lo + qx_hi * qx_hi, axis=1) / HEAD_DIM + eps)[:, None]
    qn_lo = (qx_lo * q_rstd * qw_lo).to(q_ptr.dtype.element_ty)
    qn_hi = (qx_hi * q_rstd * qw_hi).to(q_ptr.dtype.element_ty)
    q_out = q_ptr + t64 * q_hidden
    tl.store(q_out + q_offs, qn_lo * cos - qn_hi * sin, mask=qh_mask)
    tl.store(q_out + q_offs + HALF_DIM, qn_hi * cos + qn_lo * sin, mask=qh_mask)

    k_in = in_row + q_hidden
    kv_offs = kvh_offs[:, None] * HEAD_DIM + half_offs[None, :]
    kx_lo = tl.load(k_in + kv_offs, mask=kvh_mask, other=0).to(tl.float32)
    kx_hi = tl.load(k_in + kv_offs + HALF_DIM, mask=kvh_mask, other=0).to(tl.float32)
    k_rstd = tl.rsqrt(tl.sum(kx_lo * kx_lo + kx_hi * kx_hi, axis=1) / HEAD_DIM + eps)[:, None]
    kn_lo = (kx_lo * k_rstd * kw_lo).to(k_ptr.dtype.element_ty)
    kn_hi = (kx_hi * k_rstd * kw_hi).to(k_ptr.dtype.element_ty)
    k_out = k_ptr + t64 * kv_hidden
    tl.store(k_out + kv_offs, kn_lo * cos - kn_hi * sin, mask=kvh_mask)
    tl.store(k_out + kv_offs + HALF_DIM, kn_hi * cos + kn_lo * sin, mask=kvh_mask)

    v_in = in_row + q_hidden + kv_hidden
    v_out = v_ptr + t64 * kv_hidden
    tl.store(v_out + kv_offs, tl.load(v_in + kv_offs, mask=kvh_mask, other=0), mask=kvh_mask)
    tl.store(v_out + kv_offs + HALF_DIM, tl.load(v_in + kv_offs + HALF_DIM, mask=kvh_mask, other=0), mask=kvh_mask)


def split_qkv_rmsnorm_rope(
    qkv: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_hidden_size: int,
    kv_hidden_size: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_vectorcore = VECTOR_CORES
    rope_dim = cos_sin_cache.shape[-1]
    batch_size = qkv.shape[0]
    total_hidden_size = q_hidden_size + kv_hidden_size * 2

    q_output = torch.empty(batch_size, q_hidden_size, device=qkv.device, dtype=qkv.dtype)
    k_output = torch.empty(batch_size, kv_hidden_size, device=qkv.device, dtype=qkv.dtype)
    v_output = torch.empty(batch_size, kv_hidden_size, device=qkv.device, dtype=qkv.dtype)

    q_head_num = q_hidden_size // head_dim
    kv_head_num = kv_hidden_size // head_dim

    if (
        0 < batch_size <= num_vectorcore
        and rope_dim == head_dim
        and head_dim >= 2
        and (head_dim & (head_dim - 1)) == 0
        and q_head_num <= 64
        and kv_head_num <= 32
    ):
        _split_qkv_rmsnorm_rope_decode_kernel[(batch_size,)](
            qkv,
            q_output,
            k_output,
            v_output,
            q_weight,
            k_weight,
            positions,
            cos_sin_cache,
            batch_size,
            eps=eps,
            Q_HEADS=q_head_num,
            KV_HEADS=kv_head_num,
            Q_HEADS_PAD=triton.next_power_of_2(q_head_num),
            KV_HEADS_PAD=triton.next_power_of_2(kv_head_num),
            HEAD_DIM=head_dim,
            HALF_DIM=head_dim // 2,
        )
        return q_output, k_output, v_output

    UB_SIZE = 87040
    factor = 5 * q_hidden_size + 3 * kv_hidden_size + rope_dim * 2 + q_head_num * rope_dim // 2
    batch_size_per_iter_per_vec = max(1, int(UB_SIZE / qkv.element_size()) // factor)
    qk_head_num_sum = q_head_num + kv_head_num
    qk_head_nums_per_iter_per_vec = batch_size_per_iter_per_vec * qk_head_num_sum
    v_batch_size_per_iter_per_vec = int(UB_SIZE / torch.bfloat16.itemsize // (kv_hidden_size + 1))

    grid = (num_vectorcore, 1, 1)
    _split_qkv_rmsnorm_rope_kernel[grid](
        input_gm_ptr=qkv,
        q_gm_ptr=q_output,
        k_gm_ptr=k_output,
        v_gm_ptr=v_output,
        q_weight_ptr=q_weight,
        k_weight_ptr=k_weight,
        batch_size=batch_size,
        q_hidden_size=q_hidden_size,
        kv_hidden_size=kv_hidden_size,
        total_hidden_size=total_hidden_size,
        eps=eps,
        HEAD_DIM=head_dim,
        ROPE_DIM=rope_dim,
        HALF_ROPE_DIM=rope_dim // 2,
        num_vectorcore=num_vectorcore,
        batch_size_per_iter_per_vec=batch_size_per_iter_per_vec,
        qk_head_nums_per_iter_per_vec=qk_head_nums_per_iter_per_vec,
        q_head_num=q_head_num,
        kv_head_num=kv_head_num,
        qk_head_num_sum=qk_head_num_sum,
        v_batch_size_per_iter_per_vec=v_batch_size_per_iter_per_vec,
        positions_gm_ptr=positions,
        cos_sin_cache_gm_ptr=cos_sin_cache,
    )
    return q_output, k_output, v_output
