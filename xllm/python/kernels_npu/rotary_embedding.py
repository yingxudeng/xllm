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

"""NPU rotary-embedding kernels."""

from __future__ import annotations

import torch
import torch_npu
from xllm_kernel.ops.positional_encoding import (
    SPLIT_QKV_RMSNORM_MROPE_OPERATION as _SPLIT_QKV_RMSNORM_MROPE_OP,
)
from xllm_kernel.ops.positional_encoding import (
    apply_qk_rotary,
    apply_rotary_embedding,
    fused_qk_norm_rope,
    mrope,
    vision_rotary_mul,
)
from xllm_kernel.ops.positional_encoding import (
    build_split_qkv_rmsnorm_mrope_gather_pattern as _kernel_build_split_qkv_rmsnorm_mrope_gather_pattern,
)
from xllm_kernel.ops.positional_encoding import (
    has_split_qkv_rmsnorm_mrope_specialization as _kernel_has_split_qkv_rmsnorm_mrope_specialization,
)
from xllm_kernel.ops.positional_encoding import inplace_partial_rotary_mul as _partial_rotary_mul
from xllm_kernel.ops.positional_encoding import (
    prepare_split_qkv_rmsnorm_mrope as _kernel_prepare_split_qkv_rmsnorm_mrope,
)
from xllm_kernel.ops.positional_encoding import (
    split_qkv_rmsnorm_mrope as _kernel_split_qkv_rmsnorm_mrope,
)


def _has_aot_split_qkv_rmsnorm_mrope(num_q_heads: int, num_kv_heads: int, head_size: int) -> bool:
    op = getattr(torch.ops.xllm_ops, "has_split_qkv_rmsnorm_mrope_specialization", None)
    return op is not None and bool(op(num_q_heads, num_kv_heads, head_size))


def has_split_qkv_rmsnorm_mrope_specialization(num_q_heads: int, num_kv_heads: int, head_size: int) -> bool:
    """Return whether either JIT xllm-kernel or AOT xllm_ops provides the specialization."""
    return _kernel_has_split_qkv_rmsnorm_mrope_specialization(
        num_q_heads, num_kv_heads, head_size
    ) or _has_aot_split_qkv_rmsnorm_mrope(num_q_heads, num_kv_heads, head_size)


def prepare_split_qkv_rmsnorm_mrope(num_q_heads: int, num_kv_heads: int, head_size: int) -> None:
    """Prepare JIT mRoPE specialization when active; AOT xllm_ops needs no warmup."""
    if _kernel_has_split_qkv_rmsnorm_mrope_specialization(num_q_heads, num_kv_heads, head_size):
        _kernel_prepare_split_qkv_rmsnorm_mrope(num_q_heads, num_kv_heads, head_size)


def build_split_qkv_rmsnorm_mrope_gather_pattern(
    rope_dim: int,
    mrope_section: list[int],
    is_interleaved: bool,
    device: torch.device,
) -> torch.Tensor:
    """Build the gather pattern matching whichever split-QKV mRoPE backend is active."""
    if _SPLIT_QKV_RMSNORM_MROPE_OP.prepared is not None:
        return _kernel_build_split_qkv_rmsnorm_mrope_gather_pattern(rope_dim, mrope_section, is_interleaved, device)
    op = getattr(torch.ops.xllm_ops, "build_split_qkv_rmsnorm_mrope_gather_pattern", None)
    if op is not None:
        return op(rope_dim, mrope_section, is_interleaved, device)
    return _kernel_build_split_qkv_rmsnorm_mrope_gather_pattern(rope_dim, mrope_section, is_interleaved, device)


def split_qkv_rmsnorm_mrope(
    qkvg: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    gather_pattern: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused split-QKV RMSNorm + partial mRoPE via xllm-kernel JIT or AOT xllm_ops."""
    if _kernel_has_split_qkv_rmsnorm_mrope_specialization(num_q_heads, num_kv_heads, head_size):
        return _kernel_split_qkv_rmsnorm_mrope(
            qkvg, q_weight, k_weight, cos_sin, gather_pattern, eps, num_q_heads, num_kv_heads, head_size
        )
    if _has_aot_split_qkv_rmsnorm_mrope(num_q_heads, num_kv_heads, head_size):
        return torch.ops.xllm_ops.split_qkv_rmsnorm_mrope(
            qkvg, q_weight, k_weight, cos_sin, gather_pattern, eps, num_q_heads, num_kv_heads, head_size
        )
    raise ValueError("unsupported fused QKV mRoPE head configuration")


def has_fused_qk_rotary(head_dim: int, dtype: torch.dtype, device: torch.device) -> bool:
    return device.type == "npu" and dtype in (torch.float16, torch.bfloat16, torch.float32) and head_dim in (64, 128)


@torch.library.custom_op("xllm_python::interleaved_rotary_embedding", mutates_args=())
def interleaved_rotary_embedding(
    value: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE to a tensor whose rotary halves are interleaved.

    Args:
        value: Tensor of shape ``[num_tokens, num_heads, head_dim]``.
        cosine: Cosine table broadcastable over ``value``.
        sine: Sine table broadcastable over ``value``.

    Returns:
        A tensor with the shape and dtype of ``value``.
    """
    num_tokens, num_heads, head_dim = value.shape
    output = torch_npu.npu_interleave_rope(value.view(num_tokens, num_heads, 1, head_dim), cosine, sine)
    return output.view(num_tokens, num_heads, head_dim)


def inplace_partial_rotary_mul(
    value: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    start: int,
    end: int,
) -> None:
    """Apply interleaved RoPE to one slice of ``value`` in place."""
    if value.dim() == 2:
        value_4d = value.unsqueeze(1).unsqueeze(1)
    elif value.dim() == 3:
        value_4d = value.unsqueeze(1)
    else:
        raise ValueError("inplace_partial_rotary_mul expects a 2D or 3D tensor")
    _partial_rotary_mul(value_4d, cosine, sine, start, end)


def npu_inplace_partial_rotary_mul(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rope_start_dim: int,
    rope_head_dim: int,
    inverse: bool = False,
) -> torch.Tensor:
    """In-place partial interleaved RoPE on the ``[rope_start_dim:rope_start_dim + rope_head_dim]`` slice.

    Mirrors C++ ``apply_partial_rope`` (deepseek_sparse_attention.cpp:151-190):
    x is 3D ``[M, n_head, head_dim]``; cos/sin are 2D ``[M, rope_head_dim]``
    (per-token, no head dim). Reshaped to 4D for the NPU kernel
    (``aclnnInplacePartialRotaryMul``, rotary_mode="interleave",
    partial_slice=[rope_start_dim, rope_start_dim+rope_head_dim] -- a half-open
    range, NOT [start, length]). Modifies x in place.
    """
    x4d = x.unsqueeze(2)  # [M, n_head, 1, head_dim]
    cos4d = cos.view(cos.size(0), 1, 1, cos.size(1))
    sin_cache = -sin if inverse else sin
    sin4d = sin_cache.view(sin.size(0), 1, 1, sin.size(1))
    _partial_rotary_mul(x4d, cos4d, sin4d, int(rope_start_dim), int(rope_start_dim + rope_head_dim))
    return x


__all__ = [
    "apply_qk_rotary",
    "apply_rotary_embedding",
    "build_split_qkv_rmsnorm_mrope_gather_pattern",
    "fused_qk_norm_rope",
    "has_fused_qk_rotary",
    "has_split_qkv_rmsnorm_mrope_specialization",
    "inplace_partial_rotary_mul",
    "interleaved_rotary_embedding",
    "mrope",
    "npu_inplace_partial_rotary_mul",
    "prepare_split_qkv_rmsnorm_mrope",
    "split_qkv_rmsnorm_mrope",
    "vision_rotary_mul",
]
