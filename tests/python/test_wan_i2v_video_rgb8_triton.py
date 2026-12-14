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

"""Unit tests for fused Ascend Triton video [-1, 1] -> RGB8 conversion."""

from __future__ import annotations

import pytest
import torch

from xllm.python.kernels_npu.triton.dit_video_rgb8 import triton_video_bcfhw_to_bfchw_rgb8


def _reference_rgb8(video: torch.Tensor) -> torch.Tensor:
    out = video.float().mul(0.5).add_(0.5).clamp_(0, 1).mul_(255).to(torch.uint8)
    return out.permute(0, 2, 1, 3, 4).contiguous()


def test_triton_video_rgb8_cpu_returns_none() -> None:
    video = torch.randn(1, 3, 4, 32, 32, dtype=torch.float32)
    assert triton_video_bcfhw_to_bfchw_rgb8(video) is None


def test_triton_video_rgb8_npu_bit_exact() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU not available")

    device = torch.device("npu:0")

    # Non-contiguous and empty inputs return None cleanly.
    nc = torch.randn(1, 3, 4, 32, 64, device=device, dtype=torch.float32).transpose(-1, -2)
    assert triton_video_bcfhw_to_bfchw_rgb8(nc) is None
    empty = torch.empty(1, 3, 0, 32, 32, device=device, dtype=torch.float32)
    assert triton_video_bcfhw_to_bfchw_rgb8(empty) is None

    for shape in (
        (1, 3, 5, 37, 53),  # non-aligned tail
        (2, 3, 9, 128, 192),  # multi-batch
        (1, 3, 21, 480, 832),  # 480p
    ):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            video = torch.randn(*shape, device=device, dtype=dtype).clamp(-1.5, 1.5)
            video[..., 0, 0] = -2.0
            video[..., 0, 1] = -1.0
            video[..., 0, 2] = 0.0
            video[..., 0, 3] = 1.0
            video[..., 0, 4] = 2.0
            got = triton_video_bcfhw_to_bfchw_rgb8(video)
            assert got is not None
            assert got.is_contiguous()
            ref = _reference_rgb8(video)
            assert torch.equal(got, ref)
