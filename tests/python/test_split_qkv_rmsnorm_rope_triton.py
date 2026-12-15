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

"""Unit tests for NPU Triton split_qkv_rmsnorm_rope decode fast path."""

from __future__ import annotations

import pytest
import torch
from xllm_kernel.ops.positional_encoding._triton._rope import split_qkv_rmsnorm_rope


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401

        return torch.npu.is_available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")


def _reference_split_qkv_rmsnorm_rope(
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
    tokens = qkv.shape[0]
    q_heads = q_hidden_size // head_dim
    kv_heads = kv_hidden_size // head_dim
    q_in = qkv[:, :q_hidden_size].view(tokens, q_heads, head_dim)
    k_in = qkv[:, q_hidden_size : q_hidden_size + kv_hidden_size].view(tokens, kv_heads, head_dim)
    v_out = qkv[:, q_hidden_size + kv_hidden_size :].contiguous()

    def _norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        return (xf * rstd * w.float()).to(qkv.dtype)

    q_n = _norm(q_in, q_weight)
    k_n = _norm(k_in, k_weight)
    cs = cos_sin_cache[positions]
    half = head_dim // 2
    cos = cs[:, :half].unsqueeze(1)
    sin = cs[:, half:].unsqueeze(1)

    def _rope(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)

    return _rope(q_n).reshape(tokens, q_hidden_size), _rope(k_n).reshape(tokens, kv_hidden_size), v_out


@pytest.mark.parametrize(
    ("q_heads", "kv_heads", "head_dim", "tokens"),
    [
        (32, 8, 128, 1),
        (32, 8, 128, 16),
        (32, 8, 128, 48),
        (32, 8, 128, 49),  # boundary into large-batch kernel
        (40, 8, 128, 8),  # non-power-of-2 Q heads (Qwen3-32B / 14B)
        (16, 4, 128, 12),
        (8, 2, 128, 4),
        (8, 2, 128, 128),
    ],
)
def test_split_qkv_rmsnorm_rope_matches_reference(
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    tokens: int,
) -> None:
    torch.manual_seed(q_heads * 1000 + tokens)
    q_hidden = q_heads * head_dim
    kv_hidden = kv_heads * head_dim
    qkv = torch.randn((tokens, q_hidden + 2 * kv_hidden), device="npu", dtype=torch.bfloat16)
    cos_sin = torch.randn((2048, head_dim), device="npu", dtype=torch.bfloat16)
    positions = torch.randint(0, 2048, (tokens,), device="npu", dtype=torch.int64)
    qw = torch.randn((head_dim,), device="npu", dtype=torch.bfloat16)
    kw = torch.randn((head_dim,), device="npu", dtype=torch.bfloat16)

    q_ref, k_ref, v_ref = _reference_split_qkv_rmsnorm_rope(
        qkv, cos_sin, positions, qw, kw, q_hidden, kv_hidden, head_dim, 1e-6
    )
    q_out, k_out, v_out = split_qkv_rmsnorm_rope(qkv, cos_sin, positions, qw, kw, q_hidden, kv_hidden, head_dim, 1e-6)
    torch.npu.synchronize()
    assert torch.equal(v_out, v_ref)
    assert torch.allclose(q_out, q_ref, atol=2e-2, rtol=2e-2)
    assert torch.allclose(k_out, k_ref, atol=2e-2, rtol=2e-2)


def test_split_qkv_rmsnorm_rope_decode_npu_graph() -> None:
    torch.manual_seed(188)
    q_heads, kv_heads, head_dim, tokens = 16, 4, 128, 16
    q_hidden, kv_hidden = q_heads * head_dim, kv_heads * head_dim
    qkv = torch.randn((tokens, q_hidden + 2 * kv_hidden), device="npu", dtype=torch.bfloat16)
    cos_sin = torch.randn((1024, head_dim), device="npu", dtype=torch.bfloat16)
    positions = torch.randint(0, 1024, (tokens,), device="npu", dtype=torch.int64)
    qw = torch.randn((head_dim,), device="npu", dtype=torch.bfloat16)
    kw = torch.randn((head_dim,), device="npu", dtype=torch.bfloat16)

    q_ref, k_ref, v_ref = split_qkv_rmsnorm_rope(qkv, cos_sin, positions, qw, kw, q_hidden, kv_hidden, head_dim, 1e-6)
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        qg, kg, vg = split_qkv_rmsnorm_rope(qkv, cos_sin, positions, qw, kw, q_hidden, kv_hidden, head_dim, 1e-6)
    torch.npu.synchronize()
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(qg, q_ref)
    assert torch.equal(kg, k_ref)
    assert torch.equal(vg, v_ref)
    del g
    torch.npu.empty_cache()
