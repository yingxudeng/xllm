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
"""Parity tests for Qwen3-VL / Qwen3.5-VL VisionBlock fused add+LayerNorm on NPU."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python.models.qwen3_vl import _fused_vision_add_layer_norm


def test_vision_block_add_layernorm_cpu_fallback() -> None:
    torch.manual_seed(0)
    ln = nn.LayerNorm(64, eps=1e-6)
    x = torch.randn(16, 64)
    b = torch.randn(16, 64)
    summed, normed = _fused_vision_add_layer_norm(x, b, ln)
    assert torch.equal(summed, x + b)
    assert torch.equal(normed, ln(x + b))


def test_vision_block_add_layernorm_npu_parity() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        ln = nn.LayerNorm(1152, eps=1e-6).to(device="npu", dtype=dtype)
        # Exercise both eager >= 1024 (fused) and < 1024 (gated fallback)
        for rows in (256, 1024, 4096):
            x = torch.randn(rows, 1152, device="npu", dtype=dtype)
            b = torch.randn(rows, 1152, device="npu", dtype=dtype)
            summed, normed = _fused_vision_add_layer_norm(x, b, ln)
            ref_sum = x + b
            ref_norm = ln(ref_sum)
            assert F.cosine_similarity(summed.float().flatten(), ref_sum.float().flatten(), dim=0).item() > 0.9999
            assert F.cosine_similarity(normed.float().flatten(), ref_norm.float().flatten(), dim=0).item() > 0.9999
