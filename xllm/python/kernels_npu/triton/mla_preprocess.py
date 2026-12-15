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

"""Fused Ascend Triton MLA KV split+RMSNorm+interleave-RoPE and Q-A norm+quant kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MAX_QA_GRAPH_TOKENS = 512


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _is_capturing() -> bool:
    is_cap = getattr(torch.npu, "is_current_stream_capturing", None)
    return bool(is_cap is not None and is_cap())


@triton.jit
def _mla_kv_norm_interleave_rope_kernel(
    kv_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    k_lat_ptr,
    k_pe_ptr,
    num_tokens,
    eps,
    KV_LORA: tl.constexpr,
    ROPE_D: tl.constexpr,
    HALF_R: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    kv_stride: tl.constexpr = KV_LORA + ROPE_D
    l_offs = tl.arange(0, KV_LORA)
    r_offs = tl.arange(0, ROPE_D)
    h_offs = tl.arange(0, HALF_R)
    w = tl.load(w_ptr + l_offs).to(tl.float32)

    t = pid
    while t < num_tokens:
        t_i64 = t.to(tl.int64)
        base = kv_ptr + t_i64 * kv_stride

        # K latent RMSNorm
        kl = tl.load(base + l_offs).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(kl * kl, axis=0) / KV_LORA + eps)
        kl_out = (kl * rstd * w).to(k_lat_ptr.dtype.element_ty)
        tl.store(k_lat_ptr + t_i64 * KV_LORA + l_offs, kl_out)

        # Interleaved RoPE matching torch_npu.npu_interleave_rope:
        # input [e0, o0, e1, o1, ...] -> output [e*c1 - o*s1, o*c2 + e*s2]
        xr = tl.load(base + KV_LORA + r_offs).to(tl.float32)
        x_even, x_odd = tl.split(tl.reshape(xr, (HALF_R, 2)))
        c1 = tl.load(cos_ptr + t_i64 * ROPE_D + h_offs).to(tl.float32)
        c2 = tl.load(cos_ptr + t_i64 * ROPE_D + HALF_R + h_offs).to(tl.float32)
        s1 = tl.load(sin_ptr + t_i64 * ROPE_D + h_offs).to(tl.float32)
        s2 = tl.load(sin_ptr + t_i64 * ROPE_D + HALF_R + h_offs).to(tl.float32)
        o1 = x_even * c1 - x_odd * s1
        o2 = x_odd * c2 + x_even * s2
        out_base = k_pe_ptr + t_i64 * ROPE_D
        tl.store(out_base + h_offs, o1.to(k_pe_ptr.dtype.element_ty))
        tl.store(out_base + HALF_R + h_offs, o2.to(k_pe_ptr.dtype.element_ty))
        t += num_progs


@triton.jit
def _mla_qa_rmsnorm_dynquant_kernel(
    qkv_a_ptr,
    w_ptr,
    qc_bf16_ptr,
    qc_i8_ptr,
    qc_scale_ptr,
    num_tokens,
    kv_dim,
    q_lora,
    eps,
    BLOCK_Q: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    stride = kv_dim + q_lora
    offs = tl.arange(0, BLOCK_Q)
    mask = offs < q_lora
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    t = pid
    while t < num_tokens:
        t_i64 = t.to(tl.int64)
        x = tl.load(qkv_a_ptr + t_i64 * stride + kv_dim + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / q_lora
        rstd = tl.rsqrt(var + eps)
        y_out = (x * rstd * w).to(qc_bf16_ptr.dtype.element_ty)
        tl.store(qc_bf16_ptr + t_i64 * q_lora + offs, y_out, mask=mask)

        yf = y_out.to(tl.float32)
        amax = tl.max(tl.abs(yf), axis=0)
        scale = tl.where(amax > 0.0, amax / 127.0, 1.0)
        inv_scale = tl.where(amax > 0.0, 127.0 / amax, 0.0)
        scaled = yf * inv_scale
        q_val = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), -tl.floor(-scaled + 0.5))
        q_i8 = tl.maximum(tl.minimum(q_val, 127.0), -127.0).to(tl.int8)
        tl.store(qc_i8_ptr + t_i64 * q_lora + offs, q_i8, mask=mask)
        tl.store(qc_scale_ptr + t_i64, scale)
        t += num_progs


def triton_mla_kv_norm_interleave_rope(
    kv: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    kv_norm_epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse MLA kv.split + RMSNorm(k_latent) + npu_interleave_rope(k_rope) into 1 kernel.

    Returns ``(k_latent [T, 1, kv_lora_rank], k_pe [T, 1, qk_rope_head_dim])``,
    or ``None`` to fall back when preconditions are unmet.
    """
    device = kv.device
    if (
        device.type != "npu"
        or kv_norm_weight.device != device
        or rope_cos.device != device
        or rope_sin.device != device
    ):
        return None
    if kv.ndim != 2 or kv.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    if kv_norm_weight.dtype != kv.dtype or rope_cos.dtype != kv.dtype or rope_sin.dtype != kv.dtype:
        return None
    num_tokens = kv.shape[0]
    if (
        num_tokens <= 0
        or kv.shape[1] != kv_lora_rank + qk_rope_head_dim
        or kv_norm_weight.shape != (kv_lora_rank,)
        or not _is_power_of_two(kv_lora_rank)
        or not _is_power_of_two(qk_rope_head_dim)
        or qk_rope_head_dim < 2
        or kv_lora_rank > 2048
        or qk_rope_head_dim > 256
    ):
        return None
    if rope_cos.numel() != num_tokens * qk_rope_head_dim or rope_sin.numel() != num_tokens * qk_rope_head_dim:
        return None
    if not (kv_norm_weight.is_contiguous() and rope_cos.is_contiguous() and rope_sin.is_contiguous()):
        return None
    # Allow kv to be a contiguous [T, kv_dim] tensor (including sliced view only if contiguous).
    if not kv.is_contiguous():
        return None

    k_latent = torch.empty((num_tokens, 1, kv_lora_rank), dtype=kv.dtype, device=device)
    k_pe = torch.empty((num_tokens, 1, qk_rope_head_dim), dtype=kv.dtype, device=device)
    grid = (min(_NUM_VECTOR_CORES, num_tokens),)
    _mla_kv_norm_interleave_rope_kernel[grid](
        kv,
        kv_norm_weight,
        rope_cos,
        rope_sin,
        k_latent,
        k_pe,
        num_tokens,
        kv_norm_epsilon,
        KV_LORA=kv_lora_rank,
        ROPE_D=qk_rope_head_dim,
        HALF_R=qk_rope_head_dim // 2,
    )
    return k_latent, k_pe


def triton_mla_qa_rmsnorm_dynamic_quant(
    qkv_a: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_dim: int,
    q_lora_rank: int,
    q_norm_epsilon: float,
    *,
    force_enable: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fuse strided q_a slice + RMSNorm + per-token dynamic INT8 quant returning both FP & INT8.

    Gated to NPUGraph capture with ``num_tokens <= 512`` (where 1.21x-1.77x speedup
    is observed vs split+rms_norm+dynamic_quant, with zero eager regression).
    Returns ``(q_c, q_c_int8, q_c_scale)`` or ``None`` to fall back.
    """
    device = qkv_a.device
    if device.type != "npu" or q_norm_weight.device != device:
        return None
    if not force_enable and not _is_capturing():
        return None
    if qkv_a.ndim != 2 or qkv_a.dtype not in (torch.bfloat16, torch.float16):
        return None
    num_tokens = qkv_a.shape[0]
    if (
        num_tokens <= 0
        or (not force_enable and num_tokens > _MAX_QA_GRAPH_TOKENS)
        or qkv_a.shape[1] != kv_dim + q_lora_rank
        or q_norm_weight.shape != (q_lora_rank,)
        or q_norm_weight.dtype != qkv_a.dtype
        or q_lora_rank <= 0
        or q_lora_rank > 4096
        or not (qkv_a.is_contiguous() and q_norm_weight.is_contiguous())
    ):
        return None

    q_c = torch.empty((num_tokens, q_lora_rank), dtype=qkv_a.dtype, device=device)
    q_c_int8 = torch.empty((num_tokens, q_lora_rank), dtype=torch.int8, device=device)
    q_c_scale = torch.empty((num_tokens,), dtype=torch.float32, device=device)
    block_q = triton.next_power_of_2(q_lora_rank)
    grid = (min(_NUM_VECTOR_CORES, num_tokens),)
    _mla_qa_rmsnorm_dynquant_kernel[grid](
        qkv_a,
        q_norm_weight,
        q_c,
        q_c_int8,
        q_c_scale,
        num_tokens,
        kv_dim,
        q_lora_rank,
        q_norm_epsilon,
        BLOCK_Q=block_q,
    )
    return q_c, q_c_int8, q_c_scale
