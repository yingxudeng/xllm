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

"""Unit tests for Ascend Triton MiniMax-H3 VAE pixel kernels."""

from __future__ import annotations

import pytest
import torch


def test_minimax_vae_pixels_triton_cpu_returns_none() -> None:
    try:
        from xllm.python.kernels_npu.triton.minimax_vae_pixels import (
            triton_minimax_vae_decode_pixels,
            triton_minimax_vae_encode_normalize,
        )
    except ImportError:
        pytest.skip("triton not available")

    x = torch.randn(1, 3, 2, 64, 64, dtype=torch.float32)
    u8 = torch.randint(0, 256, (1, 3, 2, 64, 64), dtype=torch.uint8)
    assert triton_minimax_vae_decode_pixels(x, packed_rgb24=False) is None
    assert triton_minimax_vae_decode_pixels(x, packed_rgb24=True) is None
    assert triton_minimax_vae_encode_normalize(u8) is None


def test_minimax_vae_pixels_triton_npu_exact() -> None:
    try:
        import torch_npu  # noqa: F401

        from xllm.python.kernels_npu.triton.minimax_vae_pixels import (
            triton_minimax_vae_decode_pixels,
            triton_minimax_vae_encode_normalize,
        )
    except ImportError:
        pytest.skip("torch_npu or triton not available")
    if not torch.npu.is_available():
        pytest.skip("NPU not available")

    device = torch.device("npu:0")
    pm = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1, 1)
    ps = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1, 1)

    for shape in ((1, 3, 3, 65, 71), (2, 3, 2, 64, 128)):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            x = torch.randn(shape, dtype=dtype, device=device) * 3.0
            x_clone = x.clone()
            ref_pix = x.mul(ps.to(dtype)).add(pm.to(dtype)).clamp(0, 1)
            ref_fchw = ref_pix.permute(0, 2, 1, 3, 4).contiguous()
            got_fchw = triton_minimax_vae_decode_pixels(x, packed_rgb24=False)
            assert got_fchw is not None
            assert torch.equal(x, x_clone)  # non-mutating
            if dtype == torch.float32:
                assert torch.equal(got_fchw, ref_fchw)
            else:
                torch.testing.assert_close(got_fchw, ref_fchw, atol=2e-2, rtol=2e-2)

            ref_rgb24 = ref_pix.mul(255.0).to(torch.uint8).permute(0, 2, 3, 4, 1).contiguous()
            got_rgb24 = triton_minimax_vae_decode_pixels(x, packed_rgb24=True)
            assert got_rgb24 is not None
            if dtype == torch.float32:
                assert torch.equal(got_rgb24, ref_rgb24)
            else:
                assert (got_rgb24.int() - ref_rgb24.int()).abs().max().item() <= 2

        u8 = torch.randint(0, 256, shape, dtype=torch.uint8, device=device)
        ref_enc = (u8.to(torch.float32).div(255.0) - pm) / ps
        got_enc = triton_minimax_vae_encode_normalize(u8)
        assert got_enc is not None
        torch.testing.assert_close(got_enc, ref_enc, atol=1e-5, rtol=1e-5)

    # Guard checks: tiny plane and non-contiguous return None cleanly.
    tiny = torch.randn(1, 3, 1, 8, 8, dtype=torch.float32, device=device)
    assert triton_minimax_vae_decode_pixels(tiny) is None
    assert triton_minimax_vae_encode_normalize(tiny) is None
    non_contig = torch.randn(1, 3, 2, 64, 64, dtype=torch.float32, device=device).transpose(3, 4)
    assert triton_minimax_vae_decode_pixels(non_contig) is None
