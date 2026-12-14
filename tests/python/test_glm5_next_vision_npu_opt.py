# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Ascend NPU precision and parity tests for GLM-5.3-Flash ViT kernel fusion."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.models.glm5_next_vl import (
    Glm5NextVisionConfig,
    Glm5NextVisionModel,
    VisionRotaryEmbedding,
    _apply_rotary_pos_emb_vision,
)
from xllm.python.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_npu(),
    reason="requires Ascend NPU runtime",
)


def test_vision_rotary_embedding_preserves_fp32_inv_freq_after_bf16_cast() -> None:
    rotary = VisionRotaryEmbedding(32).to(device="npu", dtype=torch.bfloat16)
    assert rotary.inv_freq.dtype == torch.float32
    assert rotary.inv_freq.device.type == "npu"


def test_vision_rotary_mul_npu_matches_fp32_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("npu")
    gen = torch.Generator().manual_seed(77)
    q = torch.randn(128, 16, 64, generator=gen, dtype=torch.bfloat16).to(device)
    k = torch.randn(128, 16, 64, generator=gen, dtype=torch.bfloat16).to(device)
    angles = torch.randn(128, 64, generator=gen, dtype=torch.float32).to(device)
    cos, sin = angles.cos(), angles.sin()

    monkeypatch.setenv("XLLM_NPU_FUSED_VIT", "1")
    qf, kf = _apply_rotary_pos_emb_vision(q, k, cos, sin)
    monkeypatch.setenv("XLLM_NPU_FUSED_VIT", "0")
    qr, kr = _apply_rotary_pos_emb_vision(q, k, cos, sin)

    torch.testing.assert_close(qf, qr, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(kf, kr, atol=2e-2, rtol=1e-2)


def test_glm5_next_vision_model_fused_matches_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("npu")
    cfg = Glm5NextVisionConfig(
        depth=4,
        hidden_size=256,
        num_heads=4,
        intermediate_size=512,
        out_hidden_size=256,
        projection_intermediate_size=512,
        patch_size=14,
        temporal_patch_size=2,
        spatial_merge_size=2,
        swiglu_limit=10.0,
    )
    gen = torch.Generator().manual_seed(88)
    model = Glm5NextVisionModel(cfg).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.bfloat16) * 0.02)
            else:
                p.copy_(
                    torch.ones(p.shape, dtype=torch.bfloat16)
                    if p.numel() == cfg.hidden_size
                    else torch.zeros(p.shape, dtype=torch.bfloat16)
                )

    grid_thw = torch.tensor([[1, 8, 8], [2, 6, 6], [1, 10, 8]], dtype=torch.int64, device=device)
    total_patches = int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item())
    pixel_values = torch.randn(
        total_patches,
        cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size,
        generator=gen,
        dtype=torch.bfloat16,
    ).to(device)

    with torch.inference_mode():
        monkeypatch.setenv("XLLM_NPU_FUSED_VIT", "0")
        eager = model(pixel_values, grid_thw)

        model.process_weights_after_loading()
        monkeypatch.setenv("XLLM_NPU_FUSED_VIT", "1")
        fused = model(pixel_values, grid_thw)

    assert fused.shape == eager.shape
    cos_sim = F.cosine_similarity(fused.float().flatten(), eager.float().flatten(), dim=0).item()
    max_diff = (fused.float() - eager.float()).abs().max().item()
    assert cos_sim > 0.9995, f"cosine similarity too low: {cos_sim}"
    assert max_diff < 5e-2, f"max abs diff too large: {max_diff}"
