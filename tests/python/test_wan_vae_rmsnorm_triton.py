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

"""Unit tests for fused Ascend Triton channel-first Wan2.1 VAE RMSNorm."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.kernels_npu.triton.wan_vae_rmsnorm import triton_wan_vae_rmsnorm_channel_first


def _reference_wan_rmsnorm(
    x: torch.Tensor,
    scale: float,
    gamma: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    normalized = F.normalize(x, dim=1)
    output = normalized.mul_(scale).mul_(gamma)
    return output + bias if bias is not None else output


def test_triton_wan_vae_rmsnorm_cpu_and_gating_return_none() -> None:
    x = torch.randn(1, 96, 1, 256, 256, dtype=torch.float32)
    gamma = torch.randn(96, 1, 1, 1, dtype=torch.float32)
    assert triton_wan_vae_rmsnorm_channel_first(x, 96**0.5, gamma, None) is None


def test_triton_wan_vae_rmsnorm_npu_matches_reference() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU not available")

    device = torch.device("npu:0")

    # Small spatial plane below threshold returns None so caller uses baseline.
    x_small = torch.randn(1, 384, 1, 60, 104, device=device, dtype=torch.float32)
    g_small = torch.randn(384, 1, 1, 1, device=device, dtype=torch.float32)
    assert triton_wan_vae_rmsnorm_channel_first(x_small, 384**0.5, g_small, None) is None

    # FP16 falls back cleanly because F.normalize eps=1e-12 underflows in FP16.
    x_fp16 = torch.randn(1, 96, 1, 256, 256, device=device, dtype=torch.float16)
    g_fp16 = torch.randn(96, 1, 1, 1, device=device, dtype=torch.float16)
    assert triton_wan_vae_rmsnorm_channel_first(x_fp16, 96**0.5, g_fp16, None) is None

    # Non-contiguous tensor returns None cleanly.
    x_nc = torch.randn(1, 96, 1, 320, 180, device=device, dtype=torch.float32).transpose(-1, -2)
    g_nc = torch.randn(96, 1, 1, 1, device=device, dtype=torch.float32)
    assert triton_wan_vae_rmsnorm_channel_first(x_nc, 96**0.5, g_nc, None) is None

    for shape in (
        (1, 384, 1, 180, 320),  # 57600 (BLOCK_S=2048)
        (1, 192, 1, 192, 257),  # non-aligned 49344 (tail mask)
        (2, 96, 1, 180, 320),  # multi-batch
        (1, 96, 1, 720, 1280),  # 921600 (BLOCK_S=4096)
    ):
        channels = shape[1]
        scale = channels**0.5
        for dtype in (torch.float32, torch.bfloat16):
            for has_bias in (False, True):
                x = torch.randn(*shape, device=device, dtype=dtype)
                if shape == (1, 192, 1, 192, 257):
                    # Exercise zero-vector clamp_min(1e-12) stability.
                    x[:, :, :, 0, 0] = 0.0
                gamma = torch.randn(channels, 1, 1, 1, device=device, dtype=dtype)
                bias = torch.randn(channels, 1, 1, 1, device=device, dtype=dtype) if has_bias else None

                got = triton_wan_vae_rmsnorm_channel_first(x, scale, gamma, bias)
                assert got is not None
                ref = _reference_wan_rmsnorm(x, scale, gamma, bias)

                atol = 1e-4 if dtype == torch.float32 else 3e-2
                rtol = 1e-4 if dtype == torch.float32 else 3e-2
                torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)
