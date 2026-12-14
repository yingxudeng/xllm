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
"""Bit-exact parity and NPUGraph capture tests for Triton gather_full_rope."""

from __future__ import annotations

import pytest
import torch

from xllm.python.kernels_npu.triton.gather_full_rope import (
    supports_triton_gather_full_rope,
    triton_gather_full_rope,
)
from xllm.python.layers.rotary_embedding import gather_half_rope_cos_sin


def _ref_gather_full_rope(cache: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rc, rs = gather_half_rope_cos_sin(cache, positions)
    head_dim = cache.size(1)
    num_tokens = positions.size(0)
    return (
        torch.cat((rc, rc), dim=-1).view(1, num_tokens, 1, head_dim),
        torch.cat((rs, rs), dim=-1).view(1, num_tokens, 1, head_dim),
    )


def test_gather_full_rope_cpu_gating() -> None:
    cache = torch.randn(32, 64)
    pos = torch.arange(8, dtype=torch.int64)
    assert supports_triton_gather_full_rope(cache, pos) is False


def test_gather_full_rope_triton_npu_and_graph_parity() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for head_dim in (64, 128):
            cache = torch.randn(4096, head_dim, dtype=dtype, device="npu")
            for pos_dtype in (torch.int32, torch.int64):
                pos = torch.randint(0, 4096, (65,), dtype=pos_dtype, device="npu")
                # Eager mode must be gated off to avoid host launch overhead
                assert supports_triton_gather_full_rope(cache, pos) is False

                c_ref, s_ref = _ref_gather_full_rope(cache, pos.to(torch.int64))
                c_out, s_out = triton_gather_full_rope(cache, pos)
                assert c_out.shape == c_ref.shape and c_out.dtype == c_ref.dtype
                assert torch.equal(c_out, c_ref) and torch.equal(s_out, s_ref)

    # Verify real NPUGraph capture enables supports_triton_gather_full_rope and replays bit-exact
    cache = torch.randn(2048, 128, dtype=torch.bfloat16, device="npu")
    pos = torch.randint(0, 2048, (32,), dtype=torch.int64, device="npu")
    # Warmup Triton JIT before graph capture
    _ = triton_gather_full_rope(cache, pos)
    torch.npu.synchronize()

    captured_supported = False
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        captured_supported = supports_triton_gather_full_rope(cache, pos)
        c_buf, s_buf = triton_gather_full_rope(cache, pos)
    assert captured_supported is True
    pos.copy_(torch.randint(0, 2048, (32,), dtype=torch.int64, device="npu"))
    g.replay()
    torch.npu.synchronize()
    c_ref, s_ref = _ref_gather_full_rope(cache, pos)
    assert torch.equal(c_buf, c_ref) and torch.equal(s_buf, s_ref)
    del g

    # Non-power-of-two half_dim must not be claimed even during capture
    bad_cache = torch.randn(64, 96, dtype=torch.bfloat16, device="npu")
    g2 = torch.npu.NPUGraph()
    with torch.npu.graph(g2):
        bad_supported = supports_triton_gather_full_rope(bad_cache, pos)
    assert bad_supported is False
    del g2
