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
"""Parity tests for Wan2.1-I2V non-overlapping Conv3d patch_embedding via CubeCore F.linear."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


def _linear_patch_embed(pe: nn.Conv3d, hidden_states: torch.Tensor) -> torch.Tensor:
    bsz, chans, frames, height, width = hidden_states.shape
    pt, ph, pw = pe.kernel_size
    gt, gh, gw = frames // pt, height // ph, width // pw
    patches = (
        hidden_states.view(bsz, chans, gt, pt, gh, ph, gw, pw)
        .permute(0, 2, 4, 6, 1, 3, 5, 7)
        .reshape(bsz, gt * gh * gw, chans * pt * ph * pw)
    )
    return F.linear(patches, pe.weight.reshape(pe.out_channels, -1), pe.bias)


def test_wan_i2v_patch_embed_linear_cpu_parity() -> None:
    torch.manual_seed(0)
    for k in ((1, 2, 2), (2, 2, 2)):
        pe = nn.Conv3d(12, 32, kernel_size=k, stride=k, bias=True)
        x = torch.randn(1, 12, 4, 8, 8)
        ref = pe(x).flatten(2).transpose(1, 2)
        out = _linear_patch_embed(pe, x)
        assert out.shape == ref.shape
        assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


def test_wan_i2v_patch_embed_linear_npu_parity() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        pe = nn.Conv3d(36, 5120, kernel_size=(1, 2, 2), stride=(1, 2, 2), bias=True).to(device="npu", dtype=dtype)
        x = torch.randn(1, 36, 5, 16, 20, dtype=dtype, device="npu")
        ref = pe(x).flatten(2).transpose(1, 2)
        out = _linear_patch_embed(pe, x)
        assert out.shape == ref.shape and out.dtype == ref.dtype
        # Verify zero extra HBM weight copy (reshaped view shares Conv3d weight storage)
        assert pe.weight.reshape(pe.out_channels, -1).data_ptr() == pe.weight.data_ptr()
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.9999, f"dtype={dtype} cos={cos}"
