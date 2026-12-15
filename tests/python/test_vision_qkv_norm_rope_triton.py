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

"""Unit tests for GLM-5.3-VL fused NPU Triton VisionAttention QKV+QKNorm+RoPE+BHSD kernel."""

from __future__ import annotations

import pytest
import torch

from xllm.python.kernels_npu.triton.vision_qkv_norm_rope import fused_vision_qkv_norm_rope_bhsd


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401

        return torch.npu.is_available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")


def _reference_qkv_norm_rope_bhsd(
    qkv_proj: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len = qkv_proj.shape[0]
    qkv = qkv_proj.reshape(seq_len, 3, num_heads, head_dim).permute(1, 0, 2, 3)
    q, k, v = qkv.unbind(0)
    qf = q.float()
    q = (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps)).to(q.dtype) * qw
    kf = k.float()
    k = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps)).to(k.dtype) * kw

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    cf, sf = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q = ((q.float() * cf) + (_rot(q.float()) * sf)).to(q.dtype)
    k = ((k.float() * cf) + (_rot(k.float()) * sf)).to(k.dtype)
    return (
        q.transpose(0, 1).unsqueeze(0).contiguous(),
        k.transpose(0, 1).unsqueeze(0).contiguous(),
        v.transpose(0, 1).unsqueeze(0).contiguous(),
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("num_heads", "head_dim", "seq_len"),
    [
        (16, 64, 17),
        (16, 64, 256),
        (8, 64, 513),
        (16, 128, 128),
    ],
)
def test_fused_vision_qkv_norm_rope_matches_reference(
    dtype: torch.dtype,
    num_heads: int,
    head_dim: int,
    seq_len: int,
) -> None:
    torch.manual_seed(seq_len + num_heads + head_dim)
    qkv = torch.randn((seq_len, 3 * num_heads * head_dim), device="npu", dtype=dtype)
    qw = torch.randn((head_dim,), device="npu", dtype=dtype)
    kw = torch.randn((head_dim,), device="npu", dtype=dtype)
    angles = torch.randn((seq_len, head_dim // 2), device="npu", dtype=torch.float32)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(dtype)

    q_ref, k_ref, v_ref = _reference_qkv_norm_rope_bhsd(qkv, qw, kw, cos, sin, num_heads, head_dim, 1e-6)
    q_out, k_out, v_out = fused_vision_qkv_norm_rope_bhsd(qkv, qw, kw, cos, sin, num_heads, head_dim, 1e-6)
    torch.npu.synchronize()

    assert torch.equal(v_out, v_ref)
    tol = 2e-2 if dtype == torch.bfloat16 else 3e-3
    assert torch.allclose(q_out, q_ref, atol=tol, rtol=tol)
    assert torch.allclose(k_out, k_ref, atol=tol, rtol=tol)


def test_fused_vision_qkv_norm_rope_npu_graph() -> None:
    torch.manual_seed(190)
    num_heads, head_dim, seq_len = 16, 64, 256
    qkv = torch.randn((seq_len, 3 * num_heads * head_dim), device="npu", dtype=torch.bfloat16)
    qw = torch.randn((head_dim,), device="npu", dtype=torch.bfloat16)
    kw = torch.randn((head_dim,), device="npu", dtype=torch.bfloat16)
    angles = torch.randn((seq_len, head_dim // 2), device="npu", dtype=torch.float32)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(torch.bfloat16)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(torch.bfloat16)

    q_ref, k_ref, v_ref = fused_vision_qkv_norm_rope_bhsd(qkv, qw, kw, cos, sin, num_heads, head_dim, 1e-6)
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        qg, kg, vg = fused_vision_qkv_norm_rope_bhsd(qkv, qw, kw, cos, sin, num_heads, head_dim, 1e-6)
    torch.npu.synchronize()
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(qg, q_ref)
    assert torch.equal(kg, k_ref)
    assert torch.equal(vg, v_ref)
    del g
    torch.npu.empty_cache()
