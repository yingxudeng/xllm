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

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xllm.python.models.glm5_next_vl import VisionPatchEmbed


def _tiny_cfg() -> SimpleNamespace:
    return SimpleNamespace(in_channels=3, hidden_size=32, temporal_patch_size=2, patch_size=4)


def test_glm53_vl_patch_embed_linear_matches_conv3d_cpu() -> None:
    torch.manual_seed(0)
    layer = VisionPatchEmbed(_tiny_cfg())
    x = torch.randn(12, 3 * 2 * 4 * 4)
    ref = layer.proj(x.view(12, 3, 2, 4, 4)).view(12, 32)
    got = layer(x)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="requires Ascend NPU")
def test_glm53_vl_patch_embed_linear_matches_conv3d_npu() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(1)
    cfg = SimpleNamespace(in_channels=3, hidden_size=1536, temporal_patch_size=2, patch_size=14)
    layer = VisionPatchEmbed(cfg).to(dtype=torch.bfloat16, device=device)
    x = torch.randn(64, 3 * 2 * 14 * 14, dtype=torch.bfloat16, device=device)
    ref = layer.proj(x.view(64, 3, 2, 14, 14)).view(64, 1536)
    got = layer(x)
    torch.testing.assert_close(got, ref, rtol=0.0, atol=0.0)
