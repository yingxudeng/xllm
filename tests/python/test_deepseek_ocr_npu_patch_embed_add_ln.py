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
"""Parity tests for DeepSeek-OCR NPU PatchEmbed linear projection and fused add+LayerNorm."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python.models.deepseek_ocr import PatchEmbed, _fused_add_layer_norm


def test_patch_embed_and_add_layernorm_cpu_fallback() -> None:
    torch.manual_seed(0)
    pe = PatchEmbed(patch_size=16, embed_dim=32)
    x = torch.randn(2, 3, 64, 64)
    out = pe(x)
    ref = pe.proj(x).permute(0, 2, 3, 1)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    ln = nn.LayerNorm(32, eps=1e-5)
    r = torch.randn(2, 16, 32)
    b = torch.randn(2, 16, 32)
    summed, normed = _fused_add_layer_norm(r, b, ln)
    assert torch.equal(summed, r + b)
    assert torch.equal(normed, ln(r + b))


def test_patch_embed_and_add_layernorm_npu_parity() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        pe = PatchEmbed(patch_size=16, embed_dim=768).to(device="npu", dtype=dtype)
        x = torch.randn(1, 3, 256, 256, device="npu", dtype=dtype)
        out = pe(x)
        ref = pe.proj(x).permute(0, 2, 3, 1)
        assert out.shape == ref.shape
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.9999, f"PatchEmbed dtype={dtype} cos={cos}"

        # Test both eager >= 1024 rows (fused) and < 1024 rows (gated fallback)
        for shape in ((1, 1025, 1024), (1, 257, 1024), (1, 64, 64, 768)):
            ln = nn.LayerNorm(shape[-1], eps=1e-5).to(device="npu", dtype=dtype)
            r = torch.randn(shape, device="npu", dtype=dtype)
            b = torch.randn(shape, device="npu", dtype=dtype)
            summed, normed = _fused_add_layer_norm(r, b, ln)
            ref_sum = r + b
            ref_norm = ln(ref_sum)
            assert F.cosine_similarity(summed.float().flatten(), ref_sum.float().flatten(), dim=0).item() > 0.9999
            assert F.cosine_similarity(normed.float().flatten(), ref_norm.float().flatten(), dim=0).item() > 0.9999
