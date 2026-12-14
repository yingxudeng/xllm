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
"""Parity tests for Ascend Triton expand_half_rope_cos_sin."""

from __future__ import annotations

import pytest
import torch

from xllm.python.layers.rotary_embedding import expand_half_rope_cos_sin


def _ref_expand(cos_sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    half = cos_sin.size(-1) // 2
    return (
        cos_sin[..., :half].repeat_interleave(2, dim=-1).contiguous(),
        cos_sin[..., half:].repeat_interleave(2, dim=-1).contiguous(),
    )


def test_expand_half_rope_cpu_fallback() -> None:
    torch.manual_seed(0)
    x = torch.randn(8, 64)
    c, s = expand_half_rope_cos_sin(x)
    c_ref, s_ref = _ref_expand(x)
    assert torch.equal(c, c_ref)
    assert torch.equal(s, s_ref)


def test_expand_half_rope_npu_bit_exact_and_graph_capture() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    from xllm.python.kernels_npu.triton.expand_rope_cos_sin import (
        can_use_triton_expand_half_rope,
        triton_expand_half_rope_cos_sin,
    )

    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for shape in ((0, 64), (1, 64), (8, 64), (257, 128), (2, 4, 64)):
            x = torch.randn(shape, device="npu", dtype=dtype)
            assert can_use_triton_expand_half_rope(x)
            c, s = triton_expand_half_rope_cos_sin(x)
            c_ref, s_ref = _ref_expand(x)
            assert torch.equal(c, c_ref)
            assert torch.equal(s, s_ref)

    # Non-power-of-two half width (e.g. 96 -> half=48) must fall back cleanly.
    x_np2 = torch.randn(8, 96, device="npu", dtype=torch.bfloat16)
    assert not can_use_triton_expand_half_rope(x_np2)

    # Verify dispatch inside real NPUGraph capture/replay.
    x_g = torch.randn(64, 64, device="npu", dtype=torch.bfloat16)
    # Warm up Triton kernel before capture
    _ = triton_expand_half_rope_cos_sin(x_g)
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        c_g, s_g = expand_half_rope_cos_sin(x_g)
    g.replay()
    torch.npu.synchronize()
    c_ref, s_ref = _ref_expand(x_g)
    assert torch.equal(c_g, c_ref)
    assert torch.equal(s_g, s_ref)
    del g
    torch.npu.synchronize()
