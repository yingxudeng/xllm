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
"""Regression tests for persistent NPU Triton Wan RMSNorm and indexed AdaLN kernels."""

from __future__ import annotations

import pytest
import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None

pytestmark = pytest.mark.skipif(
    torch_npu is None or not torch.npu.is_available(),
    reason="Ascend NPU required",
)


def _round_bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


@pytest.mark.parametrize("tokens", [1, 17, 48, 257, 1024])
@pytest.mark.parametrize("width", [1536, 5120])
def test_wan_rms_norm_persistent_exact(tokens: int, width: int) -> None:
    from xllm_kernel.ops.normalization.triton import wan_rms_norm

    torch.manual_seed(11)
    hidden = torch.randn((1, tokens, width), device="npu", dtype=torch.bfloat16)
    weight = torch.randn((width,), device="npu", dtype=torch.bfloat16)
    got = wan_rms_norm(hidden, weight, 1e-6)
    hf = hidden.float()
    inv_rms = torch.rsqrt((hf * hf).mean(dim=-1, keepdim=True) + 1e-6)
    ref = ((hf * inv_rms) * weight.float()).to(torch.bfloat16)
    assert torch.equal(got, ref)


@pytest.mark.parametrize("tokens", [1, 31, 48, 513])
@pytest.mark.parametrize("with_gate", [False, True])
def test_indexed_adaln_and_gated_residual_persistent_exact(tokens: int, with_gate: bool) -> None:
    from xllm_kernel.ops.normalization.triton import indexed_adaln, indexed_gated_residual

    torch.manual_seed(23)
    width = 5376
    # Include strided hidden/branch inputs to verify runtime stride handling.
    hidden_buf = torch.randn((1, tokens, width + 64), device="npu", dtype=torch.bfloat16)
    hidden = hidden_buf[:, :, :width]
    branch_buf = torch.randn((1, tokens, width + 64), device="npu", dtype=torch.bfloat16)
    branch = branch_buf[:, :, :width]
    gate = torch.randn((8, width), device="npu", dtype=torch.bfloat16)
    shift = torch.randn((8, width), device="npu", dtype=torch.bfloat16)
    scale = torch.randn((8, width), device="npu", dtype=torch.bfloat16)
    weight = torch.randn((width,), device="npu", dtype=torch.bfloat16)
    indices = torch.randint(0, 8, (tokens,), device="npu", dtype=torch.int32)

    res_got, mod_got = indexed_adaln(
        hidden,
        indices,
        shift,
        scale,
        weight,
        1e-6,
        gate=gate if with_gate else None,
        branch=branch if with_gate else None,
    )

    hf = hidden.float()
    if with_gate:
        gf = gate[indices.long()].unsqueeze(0).float()
        bf = branch.float()
        res_ref_f = _round_bf16(hf + _round_bf16(gf * bf))
        res_ref = res_ref_f.to(torch.bfloat16)
    else:
        res_ref_f = hf
        res_ref = hidden
    inv_rms = (res_ref_f * res_ref_f).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
    normed = _round_bf16((res_ref_f * inv_rms) * weight.float())
    sc = scale[indices.long()].unsqueeze(0).float()
    sh = shift[indices.long()].unsqueeze(0).float()
    mod_ref = (_round_bf16(normed * _round_bf16(1.0 + sc)) + sh).to(torch.bfloat16)

    assert torch.equal(res_got, res_ref)
    assert torch.equal(mod_got, mod_ref)

    if with_gate:
        gr_got = indexed_gated_residual(hidden, indices, gate, branch)
        assert torch.equal(gr_got, res_ref)
