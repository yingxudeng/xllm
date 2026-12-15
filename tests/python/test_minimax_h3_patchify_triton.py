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

"""Unit tests for Ascend Triton 2x2 video latent patchify/unpatchify."""

from __future__ import annotations

import pytest
import torch


def test_triton_patchify_cpu_returns_none() -> None:
    try:
        from xllm.python.kernels_npu.triton.dit_patchify import (
            triton_patchify_2x2,
            triton_unpatchify_2x2,
        )
    except ImportError:
        pytest.skip("triton not available")

    lat = torch.randn(1, 32, 21, 60, 104, dtype=torch.bfloat16)
    rows = torch.randn(1, 21 * 30 * 52, 128, dtype=torch.bfloat16)
    assert triton_patchify_2x2(lat, 21, 60, 104, 2, 2) is None
    assert triton_unpatchify_2x2(rows, 21, 60, 104, 2, 2) is None


def test_triton_patchify_and_unpatchify_npu_bit_exact() -> None:
    try:
        import torch_npu  # noqa: F401

        from xllm.python.kernels_npu.triton.dit_patchify import (
            triton_patchify_2x2,
            triton_unpatchify_2x2,
        )
    except ImportError:
        pytest.skip("torch_npu or triton not available")
    if not torch.npu.is_available():
        pytest.skip("NPU not available")

    device = torch.device("npu:0")
    for dtype in (torch.bfloat16, torch.float16):
        # Include non-power-of-2 channel count (C=48) and non-multiple-of-32 Wp (Wp=52, 45).
        for c, f, h, w in ((16, 21, 60, 104), (32, 21, 90, 160), (48, 17, 62, 90), (64, 15, 60, 104)):
            lat = torch.randn((1, c, f, h, w), dtype=dtype, device=device)
            ref_rows = (
                lat.reshape(1, c, f, h // 2, 2, w // 2, 2)
                .permute(0, 2, 3, 5, 1, 4, 6)
                .reshape(1, -1, c * 4)
                .contiguous()
            )
            got_rows = triton_patchify_2x2(lat, f, h, w, 2, 2)
            assert got_rows is not None
            assert torch.equal(got_rows, ref_rows)

            got_lat = triton_unpatchify_2x2(ref_rows, f, h, w, 2, 2)
            assert got_lat is not None
            assert torch.equal(got_lat, lat)

    # Guard checks: fp32, tiny tensor, non-2x2 patch, and non-contiguous return None cleanly.
    fp32_lat = torch.randn((1, 32, 21, 60, 104), dtype=torch.float32, device=device)
    assert triton_patchify_2x2(fp32_lat, 21, 60, 104, 2, 2) is None
    tiny_lat = torch.randn((1, 16, 2, 8, 8), dtype=torch.bfloat16, device=device)
    assert triton_patchify_2x2(tiny_lat, 2, 8, 8, 2, 2) is None
    assert triton_patchify_2x2(fp32_lat.to(torch.bfloat16), 21, 60, 104, 1, 2) is None
