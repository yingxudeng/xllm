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
"""Unit tests for fused Ascend Triton KDA decode input preparation."""

from __future__ import annotations

import pytest
import torch

from xllm.python.model_executor.forward_context import ForwardContext, forward_context


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return bool(torch.npu.is_available())


def _reference_prepare(
    conv_out: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    qkv_dim = num_heads * head_dim
    q, k, v = torch.split(conv_out, [qkv_dim] * 3, dim=-1)
    return (
        q.reshape(-1, num_heads, head_dim).to(torch.bfloat16).contiguous(),
        k.reshape(-1, num_heads, head_dim).to(torch.bfloat16).contiguous(),
        v.reshape(-1, num_heads, head_dim).to(torch.bfloat16).contiguous(),
        gate.reshape(-1, num_heads, head_dim).float().contiguous(),
        beta.reshape(-1, num_heads).float().contiguous(),
    )


def test_triton_kda_prepare_decode_cpu_and_eager_gates() -> None:
    from xllm.python.kernels_npu.triton.kda_prepare_decode import triton_kda_prepare_decode_inputs

    conv = torch.randn((4, 3 * 8 * 64), dtype=torch.bfloat16)
    gate = torch.randn((4, 8, 64), dtype=torch.bfloat16)
    beta = torch.randn((4, 8), dtype=torch.bfloat16)
    assert triton_kda_prepare_decode_inputs(conv, gate, beta, 8, 64, force=True) is None
    assert triton_kda_prepare_decode_inputs(conv, gate, beta, 8, 64) is None


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize(
    ("num_tokens", "num_heads", "head_dim", "dtype"),
    [
        (1, 16, 128, torch.bfloat16),
        (2, 16, 128, torch.bfloat16),
        (4, 8, 128, torch.bfloat16),
        (16, 16, 128, torch.bfloat16),
        (32, 32, 128, torch.bfloat16),
        (64, 4, 128, torch.bfloat16),
        (128, 16, 128, torch.bfloat16),
        (64, 16, 128, torch.float16),
        (32, 16, 128, torch.float32),
    ],
)
def test_triton_kda_prepare_decode_matches_reference(
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
) -> None:
    from xllm.python.kernels_npu.triton.kda_prepare_decode import triton_kda_prepare_decode_inputs

    device = torch.device("npu:0")
    torch.manual_seed(num_tokens + num_heads)
    qkv_dim = num_heads * head_dim
    conv = torch.randn((num_tokens, 3 * qkv_dim), dtype=dtype, device=device)
    gate = torch.randn((num_tokens, num_heads, head_dim), dtype=dtype, device=device)
    beta = torch.randn((num_tokens, num_heads), dtype=dtype, device=device)

    assert triton_kda_prepare_decode_inputs(conv, gate, beta, num_heads, head_dim) is None

    with forward_context(
        ForwardContext(attention_backend=None, metadata=None, device=device, layer_caches=[], acl_graph=object())
    ):
        got = triton_kda_prepare_decode_inputs(conv, gate, beta, num_heads, head_dim)
    assert got is not None
    ref = _reference_prepare(conv, gate, beta, num_heads, head_dim)
    for actual, expected in zip(got, ref, strict=True):
        assert actual.is_contiguous()
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert torch.equal(actual, expected)


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
def test_triton_kda_prepare_decode_transposed_and_npu_graph() -> None:
    from xllm.python.kernels_npu.triton.kda_prepare_decode import triton_kda_prepare_decode_inputs

    device = torch.device("npu:0")
    torch.manual_seed(42)
    num_seqs, nh, hd = 32, 16, 128
    qkv_dim = nh * hd
    conv_src = torch.randn((num_seqs, 1, 3 * qkv_dim), dtype=torch.bfloat16, device=device)
    gate_src = torch.randn((1, num_seqs, nh, hd), dtype=torch.bfloat16, device=device).transpose(0, 1)
    beta_src = torch.randn((1, num_seqs, nh), dtype=torch.bfloat16, device=device).transpose(0, 1)

    ref = _reference_prepare(conv_src, gate_src, beta_src, nh, hd)

    bad_gate = torch.randn((num_seqs, hd, nh), dtype=torch.bfloat16, device=device).transpose(1, 2)
    assert triton_kda_prepare_decode_inputs(conv_src, bad_gate, beta_src, nh, hd, force=True) is None

    with forward_context(
        ForwardContext(attention_backend=None, metadata=None, device=device, layer_caches=[], acl_graph=object())
    ):
        _ = triton_kda_prepare_decode_inputs(conv_src, gate_src, beta_src, nh, hd)
        torch.npu.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            out = triton_kda_prepare_decode_inputs(conv_src, gate_src, beta_src, nh, hd)
        torch.npu.synchronize()
        g.replay()
        torch.npu.synchronize()
    assert out is not None
    for actual, expected in zip(out, ref, strict=True):
        assert torch.equal(actual, expected)
    del g, out
    torch.npu.empty_cache()
