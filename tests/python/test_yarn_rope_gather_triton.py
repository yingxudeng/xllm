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
"""Unit tests for fused Ascend Triton 4-output YaRN RoPE gather."""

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


def _reference_yarn_rope(
    cos_sin_cache: torch.Tensor, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    half_dim = cos_sin_cache.shape[-1] // 2
    gathered = cos_sin_cache.index_select(0, positions.reshape(-1).to(torch.int64))
    half_cos = gathered[:, :half_dim].contiguous()
    half_sin = gathered[:, half_dim:].contiguous()
    cos = torch.cat([half_cos, half_cos], dim=-1).unsqueeze(1).unsqueeze(1)
    sin = torch.cat([half_sin, half_sin], dim=-1).unsqueeze(1).unsqueeze(1)
    return half_cos, half_sin, cos, sin


def test_triton_yarn_rope_cpu_and_eager_gates() -> None:
    from xllm.python.kernels_npu.triton.yarn_rope_gather import triton_gather_yarn_rope_cos_sin

    cache = torch.randn((128, 64), dtype=torch.bfloat16)
    pos = torch.randint(0, 128, (8,), dtype=torch.int64)
    assert triton_gather_yarn_rope_cos_sin(cache, pos, force=True) is None
    assert triton_gather_yarn_rope_cos_sin(cache, pos) is None


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize(
    ("num_tokens", "full_dim", "dtype", "pos_dtype"),
    [
        (1, 64, torch.bfloat16, torch.int64),
        (4, 64, torch.bfloat16, torch.int64),
        (32, 64, torch.bfloat16, torch.int64),
        (64, 64, torch.bfloat16, torch.int32),
        (256, 64, torch.float16, torch.int64),
        (1024, 64, torch.bfloat16, torch.int64),
        (32, 128, torch.float32, torch.int64),
    ],
)
def test_triton_yarn_rope_matches_reference(
    num_tokens: int,
    full_dim: int,
    dtype: torch.dtype,
    pos_dtype: torch.dtype,
) -> None:
    from xllm.python.kernels_npu.triton.yarn_rope_gather import triton_gather_yarn_rope_cos_sin

    device = torch.device("npu:0")
    torch.manual_seed(num_tokens + full_dim)
    cache = torch.randn((4096, full_dim), dtype=dtype, device=device)
    pos = torch.randint(0, 4096, (num_tokens,), dtype=pos_dtype, device=device)

    # Eager returns None by default.
    assert triton_gather_yarn_rope_cos_sin(cache, pos) is None

    with forward_context(
        ForwardContext(attention_backend=None, metadata=None, device=device, layer_caches=[], acl_graph=object())
    ):
        got = triton_gather_yarn_rope_cos_sin(cache, pos)
    assert got is not None
    ref = _reference_yarn_rope(cache, pos)
    for actual, expected in zip(got, ref, strict=True):
        assert actual.is_contiguous()
        assert actual.shape == expected.shape
        assert torch.equal(actual, expected)


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
def test_triton_yarn_rope_large_gate_empty_and_npu_graph() -> None:
    from xllm.python.kernels_npu.triton.yarn_rope_gather import triton_gather_yarn_rope_cos_sin

    device = torch.device("npu:0")
    torch.manual_seed(7)
    cache = torch.randn((8192, 64), dtype=torch.bfloat16, device=device)

    with forward_context(
        ForwardContext(attention_backend=None, metadata=None, device=device, layer_caches=[], acl_graph=object())
    ):
        # >1024 tokens falls back cleanly even inside graph context.
        assert triton_gather_yarn_rope_cos_sin(cache, torch.zeros((2048,), dtype=torch.int64, device=device)) is None

        # Empty input returns 4 empty tensors with exact shapes.
        empty = triton_gather_yarn_rope_cos_sin(cache, torch.empty((0,), dtype=torch.int64, device=device))
        assert empty is not None
        assert [tuple(t.shape) for t in empty] == [(0, 32), (0, 32), (0, 1, 1, 64), (0, 1, 1, 64)]

        # Real NPUGraph capture + replay verification.
        pos = torch.randint(0, 8192, (64,), dtype=torch.int64, device=device)
        ref = _reference_yarn_rope(cache, pos)
        _ = triton_gather_yarn_rope_cos_sin(cache, pos)
        torch.npu.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            out = triton_gather_yarn_rope_cos_sin(cache, pos)
        torch.npu.synchronize()
        g.replay()
        torch.npu.synchronize()
    assert out is not None
    for actual, expected in zip(out, ref, strict=True):
        assert torch.equal(actual, expected)
    del g, out
    torch.npu.empty_cache()
