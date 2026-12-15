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

"""Fused Ascend Triton KV split + RMSNorm + interleaved RoPE for GLM-5.2 Attn-DP."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_PERSISTENT_PROGS = 48


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@triton.jit
def _glm52_kv_norm_interleave_rope_kernel(
    kv_ptr,
    norm_w_ptr,
    cos_ptr,
    sin_ptr,
    k_latent_out_ptr,
    k_pe_out_ptr,
    num_tokens,
    kv_stride,
    cos_stride,
    sin_stride,
    eps,
    KV_LORA: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_R: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    l_offs = tl.arange(0, KV_LORA)
    r_offs = tl.arange(0, ROPE_DIM)
    h_offs = tl.arange(0, HALF_R)
    w = tl.load(norm_w_ptr + l_offs).to(tl.float32)

    t = pid
    while t < num_tokens:
        base_kv = t * kv_stride
        xl = tl.load(kv_ptr + base_kv + l_offs).to(tl.float32)
        var = tl.sum(xl * xl, axis=0) / KV_LORA
        rstd = tl.rsqrt(var + eps)
        tl.store(k_latent_out_ptr + t * KV_LORA + l_offs, xl * rstd * w)

        xr = tl.load(kv_ptr + base_kv + KV_LORA + r_offs)
        xr_pairs = tl.reshape(xr, (HALF_R, 2))
        even_x, odd_x = tl.split(xr_pairs)
        even_f = even_x.to(tl.float32)
        odd_f = odd_x.to(tl.float32)
        c1 = tl.load(cos_ptr + t * cos_stride + h_offs).to(tl.float32)
        s1 = tl.load(sin_ptr + t * sin_stride + h_offs).to(tl.float32)
        c2 = tl.load(cos_ptr + t * cos_stride + HALF_R + h_offs).to(tl.float32)
        s2 = tl.load(sin_ptr + t * sin_stride + HALF_R + h_offs).to(tl.float32)
        tl.store(k_pe_out_ptr + t * ROPE_DIM + h_offs, even_f * c1 - odd_f * s1)
        tl.store(k_pe_out_ptr + t * ROPE_DIM + HALF_R + h_offs, odd_f * c2 + even_f * s2)
        t += NUM_PROGS


def triton_glm52_kv_norm_interleave_rope(
    kv: torch.Tensor,
    norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse kv.split + kv_a_layernorm + interleaved RoPE on Ascend NPU.

    Returns ``(k_latent, k_pe)`` of shapes ``[T, 1, kv_lora_rank]`` and
    ``[T, 1, qk_rope_head_dim]``, or ``None`` when inputs are ineligible.
    """
    if (
        kv.device.type not in ("npu", "privateuseone")
        or kv.ndim != 2
        or kv.shape[0] <= 0
        or kv.shape[1] != kv_lora_rank + qk_rope_head_dim
        or kv.stride(1) != 1
        or kv.dtype not in (torch.bfloat16, torch.float16)
        or norm_weight.device != kv.device
        or norm_weight.shape != (kv_lora_rank,)
        or not norm_weight.is_contiguous()
        or rope_cos.device != kv.device
        or rope_sin.device != kv.device
        or rope_cos.ndim != 2
        or rope_sin.ndim != 2
        or rope_cos.shape != (kv.shape[0], qk_rope_head_dim)
        or rope_sin.shape != (kv.shape[0], qk_rope_head_dim)
        or rope_cos.stride(1) != 1
        or rope_sin.stride(1) != 1
        or not _is_power_of_two(kv_lora_rank)
        or not _is_power_of_two(qk_rope_head_dim)
        or qk_rope_head_dim < 2
        or kv_lora_rank > 2048
        or qk_rope_head_dim > 256
    ):
        return None

    num_tokens = int(kv.shape[0])
    k_latent = torch.empty((num_tokens, 1, kv_lora_rank), dtype=kv.dtype, device=kv.device)
    k_pe = torch.empty((num_tokens, 1, qk_rope_head_dim), dtype=kv.dtype, device=kv.device)
    num_progs = min(num_tokens, _MAX_PERSISTENT_PROGS)
    _glm52_kv_norm_interleave_rope_kernel[(num_progs,)](
        kv,
        norm_weight,
        rope_cos,
        rope_sin,
        k_latent,
        k_pe,
        num_tokens,
        kv.stride(0),
        rope_cos.stride(0),
        rope_sin.stride(0),
        float(eps),
        KV_LORA=kv_lora_rank,
        ROPE_DIM=qk_rope_head_dim,
        HALF_R=qk_rope_head_dim // 2,
        NUM_PROGS=num_progs,
    )
    return k_latent, k_pe
