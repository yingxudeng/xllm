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
"""Bit-exactness tests for persistent hoisted Wan gated residual and LN modulation kernels."""

from __future__ import annotations

import pytest
import torch


def _ref_gated_residual(hidden: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (hidden.float() + branch.float() * gate).to(torch.bfloat16)


def _ref_layer_norm_modulation(
    hidden: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float
) -> torch.Tensor:
    normed = torch.nn.functional.layer_norm(hidden.float(), (hidden.shape[-1],), eps=eps)
    return (normed * (1.0 + scale) + shift).to(torch.bfloat16)


def test_wan_persistent_gated_residual_and_ln_modulation_bit_exact() -> None:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("NPU unavailable")
    from xllm_kernel.ops.normalization._triton.wan_gated_residual import wan_gated_residual
    from xllm_kernel.ops.normalization._triton.wan_layer_norm_modulation import wan_layer_norm_modulation

    device = torch.device(f"npu:{torch_npu.npu.current_device()}")
    torch.manual_seed(31)

    for batch in (1, 2):
        for width in (1536, 5120):
            for tokens in (1, 17, 129, 1024):
                # Exercise non-contiguous outer strides (unit inner stride) as validated by the contract.
                h_buf = torch.randn(batch, tokens + 3, width, device=device, dtype=torch.bfloat16)
                b_buf = torch.randn(batch, tokens + 5, width, device=device, dtype=torch.bfloat16)
                hidden = h_buf[:, :tokens, :]
                branch = b_buf[:, :tokens, :]
                gate = torch.randn(batch, 1, width, device=device, dtype=torch.float32)
                scale = torch.randn(batch, 1, width, device=device, dtype=torch.float32)
                shift = torch.randn(batch, 1, width, device=device, dtype=torch.float32)

                got_res = wan_gated_residual(hidden, branch, gate)
                ref_res = _ref_gated_residual(hidden, branch, gate)
                assert torch.equal(got_res, ref_res)

                got_mod = wan_layer_norm_modulation(hidden, scale, shift, 1e-6)
                ref_mod = _ref_layer_norm_modulation(hidden, scale, shift, 1e-6)
                assert torch.equal(got_mod, ref_mod)

    # Verify NPUGraph capture and replay for both operators.
    h_g = torch.randn(1, 256, 5120, device=device, dtype=torch.bfloat16)
    b_g = torch.randn(1, 256, 5120, device=device, dtype=torch.bfloat16)
    g_g = torch.randn(1, 1, 5120, device=device, dtype=torch.float32)
    sc_g = torch.randn(1, 1, 5120, device=device, dtype=torch.float32)
    sh_g = torch.randn(1, 1, 5120, device=device, dtype=torch.float32)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_res = wan_gated_residual(h_g, b_g, g_g)
        out_mod = wan_layer_norm_modulation(h_g, sc_g, sh_g, 1e-6)
    h_g.copy_(torch.randn_like(h_g))
    b_g.copy_(torch.randn_like(b_g))
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(out_res, _ref_gated_residual(h_g, b_g, g_g))
    assert torch.equal(out_mod, _ref_layer_norm_modulation(h_g, sc_g, sh_g, 1e-6))
    del graph
    torch.npu.empty_cache()
