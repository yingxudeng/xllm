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
"""Parity tests for NHWC fused SAM neck[0..1] linear + LayerNorm on Ascend NPU."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python.models.deepseek_ocr import SamVisionTower


def _make_stub_tower(embed_dim: int = 768, out_chans: int = 256) -> SamVisionTower:
    return SamVisionTower(
        img_size=256,
        patch_size=16,
        embed_dim=embed_dim,
        depth=0,
        num_heads=12,
        out_chans=out_chans,
    )


def test_sam_neck_cpu_fallback() -> None:
    torch.manual_seed(0)
    tower = _make_stub_tower(embed_dim=64, out_chans=32)
    x = torch.randn(1, 3, 64, 64)
    out = tower(x)
    assert out.shape == (1, 128, 1, 1)


def test_sam_neck_nhwc_npu_parity() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        tower = _make_stub_tower(embed_dim=768, out_chans=256).to(device="npu", dtype=dtype)
        # Exercise the exact neck path inside SamVisionTower.forward with depth=0
        x = torch.randn(1, 3, 256, 256, device="npu", dtype=dtype)
        out = tower(x)
        # Compare against explicit NCHW sequential reference
        h = tower.patch_embed(x)
        h = h + tower._abs_pos(h.size(1))
        ref = tower.net_3(tower.net_2(tower.neck(h.permute(0, 3, 1, 2))))
        assert out.shape == ref.shape
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.9999, f"dtype={dtype} cos={cos}"
