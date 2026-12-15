# Copyright 2026 The xLLM Authors. All Rights Reserved.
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
# ==============================================================================
"""Tests for contiguous 8K Triton fused_sigmoid_mul on NPU."""

from __future__ import annotations

import pytest
import torch


def test_fused_sigmoid_mul_contiguous_8k_accuracy_and_graph() -> None:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("NPU unavailable")
    from xllm.python.kernels_npu.triton.fused_sigmoid_mul import fused_sigmoid_mul

    device = torch.device(f"npu:{torch_npu.npu.current_device()}")
    torch.manual_seed(69)

    for dtype in (torch.bfloat16, torch.float16):
        # Include empty, tiny, unaligned tail, and multi-wave prefill shapes.
        for shape in ((0, 2048), (1, 17), (16, 2048), (65, 2049), (1024, 4096)):
            x = torch.randn(shape, device=device, dtype=dtype)
            gate = torch.randn(shape, device=device, dtype=dtype)
            got = fused_sigmoid_mul(x, gate)
            ref = (x.float() * torch.sigmoid(gate.float())).to(dtype)
            torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-2)

    # Verify NPUGraph capture and replay.
    x_g = torch.randn(64, 2048, device=device, dtype=torch.bfloat16)
    g_g = torch.randn(64, 2048, device=device, dtype=torch.bfloat16)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_g = fused_sigmoid_mul(x_g, g_g)
    x_g.copy_(torch.randn_like(x_g))
    g_g.copy_(torch.randn_like(g_g))
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(out_g, fused_sigmoid_mul(x_g, g_g))
    del graph
    torch.npu.empty_cache()
