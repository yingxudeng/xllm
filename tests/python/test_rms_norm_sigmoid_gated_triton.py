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
"""Regression tests for persistent Ascend Triton RMSNorm + sigmoid gate."""

from __future__ import annotations

import pytest
import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None

from xllm.python.kernels_npu.triton.rms_norm import rms_norm_sigmoid_gated

pytestmark = pytest.mark.skipif(
    torch_npu is None or not torch.npu.is_available(),
    reason="Ascend NPU required",
)


def _reference(value: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    vf = value.float()
    gf = gate.float()
    wf = weight.float()
    inv_rms = torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (vf * inv_rms * wf * torch.sigmoid(gf)).to(value.dtype)


@pytest.mark.parametrize("shape", [(1, 48, 128), (11, 48, 128), (64, 48, 128), (513, 16, 128), (37, 24, 96)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rms_norm_sigmoid_gated_accuracy(shape: tuple[int, ...], dtype: torch.dtype) -> None:
    torch.manual_seed(17)
    value = torch.randn(shape, device="npu", dtype=dtype)
    gate = torch.randn(shape, device="npu", dtype=dtype)
    weight = torch.randn((shape[-1],), device="npu", dtype=dtype)
    got = rms_norm_sigmoid_gated(value, gate, weight, 1e-6)
    ref = _reference(value, gate, weight, 1e-6)
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


def test_rms_norm_sigmoid_gated_strided_and_npu_graph() -> None:
    torch.manual_seed(29)
    # Non-contiguous inner stride fallback & NPUGraph on persistent path.
    base = torch.randn((64, 48, 256), device="npu", dtype=torch.bfloat16)
    value = base[:, :, :128]
    gate = base[:, :, 128:]
    weight = torch.randn((128,), device="npu", dtype=torch.bfloat16)
    got = rms_norm_sigmoid_gated(value, gate, weight, 1e-6)
    ref = _reference(value, gate, weight, 1e-6)
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    v_contig = torch.randn((256, 48, 128), device="npu", dtype=torch.bfloat16)
    g_contig = torch.randn((256, 48, 128), device="npu", dtype=torch.bfloat16)
    _ = rms_norm_sigmoid_gated(v_contig, g_contig, weight, 1e-6)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_g = rms_norm_sigmoid_gated(v_contig, g_contig, weight, 1e-6)
    v_contig.copy_(torch.randn_like(v_contig))
    g_contig.copy_(torch.randn_like(g_contig))
    graph.replay()
    torch.npu.synchronize()
    out_e = rms_norm_sigmoid_gated(v_contig, g_contig, weight, 1e-6)
    assert torch.equal(out_g, out_e)
    del graph
    torch.npu.empty_cache()
