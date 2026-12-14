# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Parity tests for in-place Ascend Triton partial half-split RoPE in DeepseekV3Indexer."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.layers.rotary_embedding import apply_rotary_half
from xllm.python.models.deepseek_v32 import DeepseekV3Indexer


def _make_stub_indexer(head_dim: int = 128, rope_dim: int = 64) -> DeepseekV3Indexer:
    idx = DeepseekV3Indexer.__new__(DeepseekV3Indexer)
    idx.head_dim = head_dim
    idx.rope_dim = rope_dim
    return idx


def _fp32_ref(value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int) -> torch.Tensor:
    pe = value[..., :rope_dim].float()
    nope = value[..., rope_dim:]
    if value.ndim == 2:
        pe = apply_rotary_half(pe.unsqueeze(1), cos.float(), sin.float()).squeeze(1)
    else:
        pe = apply_rotary_half(pe, cos.float(), sin.float())
    return torch.cat([pe.to(value.dtype), nope], dim=-1)


def test_indexer_partial_rotary_cpu_fallback() -> None:
    torch.manual_seed(0)
    idx = _make_stub_indexer(head_dim=128, rope_dim=64)
    cos = torch.randn(4, 32)
    sin = torch.randn(4, 32)
    k = torch.randn(4, 128)
    q = torch.randn(4, 8, 128)
    assert torch.allclose(idx._apply_half_partial_rope(k, (cos, sin), "k"), _fp32_ref(k, cos, sin, 64))
    assert torch.allclose(idx._apply_half_partial_rope(q, (cos, sin), "q"), _fp32_ref(q, cos, sin, 64))


def test_indexer_partial_rotary_npu_bit_exact_and_fallbacks() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    idx = _make_stub_indexer(head_dim=128, rope_dim=64)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for num_tokens in (0, 1, 8, 64, 257):
            cos = torch.randn(num_tokens, 32, device="npu", dtype=dtype)
            sin = torch.randn(num_tokens, 32, device="npu", dtype=dtype)

            k = torch.randn(num_tokens, 128, device="npu", dtype=dtype)
            k_ref = _fp32_ref(k, cos, sin, 64)
            k_orig_ptr = k.data_ptr()
            k_out = idx._apply_half_partial_rope(k, (cos, sin), "k")
            assert k_out.data_ptr() == k_orig_ptr
            if dtype in (torch.bfloat16, torch.float16):
                assert torch.equal(k_out, k_ref)
            elif num_tokens > 0:
                assert F.cosine_similarity(k_out.flatten(), k_ref.flatten(), dim=0).item() > 0.99999

            q = torch.randn(num_tokens, 64, 128, device="npu", dtype=dtype)
            q_ref = _fp32_ref(q, cos, sin, 64)
            q_orig_ptr = q.data_ptr()
            q_out = idx._apply_half_partial_rope(q, (cos, sin), "q")
            assert q_out.data_ptr() == q_orig_ptr
            if dtype in (torch.bfloat16, torch.float16):
                assert torch.equal(q_out, q_ref)
            elif num_tokens > 0:
                assert F.cosine_similarity(q_out.flatten(), q_ref.flatten(), dim=0).item() > 0.99999

    # Non-power-of-two rope_dim // 2 (e.g. rope_dim=48 -> half=24) must fall back cleanly.
    idx_np2 = _make_stub_indexer(head_dim=96, rope_dim=48)
    q_np2 = torch.randn(4, 8, 96, device="npu", dtype=torch.bfloat16)
    cos_np2 = torch.randn(4, 24, device="npu", dtype=torch.bfloat16)
    sin_np2 = torch.randn(4, 24, device="npu", dtype=torch.bfloat16)
    out_np2 = idx_np2._apply_half_partial_rope(q_np2, (cos_np2, sin_np2), "q")
    assert out_np2.shape == q_np2.shape
