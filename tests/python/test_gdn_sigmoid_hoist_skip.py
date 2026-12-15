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
"""Regression tests for hoisted-param & pad-skip GDN sigmoid-gating Triton kernel."""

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


def _init_gdn() -> None:
    torch_npu.npu.init()
    from xllm_kernel import initialize, runtime

    if runtime._prepared is None:
        initialize(device="npu", operations=("fused_sigmoid_gating_delta_rule_update",))


def test_gdn_sigmoid_pad_slots_varlen_and_npu_graph() -> None:
    _init_gdn()
    from xllm_kernel.ops.attention.gdn import fused_sigmoid_gating_delta_rule_update

    torch.manual_seed(31)
    B, Q, H, HV, K, V = 8, 4, 4, 8, 128, 128
    tot = B * Q
    A_log = torch.randn((HV,), device="npu", dtype=torch.float32) * 0.1
    dt_bias = torch.randn((HV,), device="npu", dtype=torch.float32) * 0.1
    a = torch.randn((1, tot, HV), device="npu", dtype=torch.bfloat16)
    b = torch.randn((1, tot, HV), device="npu", dtype=torch.bfloat16)
    q = torch.randn((1, tot, H, K), device="npu", dtype=torch.bfloat16)
    k = torch.randn((1, tot, H, K), device="npu", dtype=torch.bfloat16)
    v = torch.randn((1, tot, HV, V), device="npu", dtype=torch.bfloat16)
    cu = torch.arange(0, B + 1, device="npu", dtype=torch.int32) * Q
    # Mix valid slots, padded (-1) slots, and verify slot 0 is never touched by pad slots.
    state = torch.randn((B + 2, HV, K, V), device="npu", dtype=torch.float32)
    state[0].fill_(float("nan"))  # If a pad slot read slot 0 unmasked, NaNs would poison output!
    indices = torch.tensor([1, -1, 2, -1, 3, 4, -1, 5], device="npu", dtype=torch.int32)

    out = fused_sigmoid_gating_delta_rule_update(
        a_log=A_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=q,
        k=k,
        v=v,
        b=b,
        initial_state_source=state,
        initial_state_indices=indices,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
    )
    torch.npu.synchronize()
    assert not torch.isnan(out).any(), "NaN leaked from unmasked slot-0 read on pad slot!"
    assert torch.isnan(state[0]).all(), "Slot 0 must remain untouched by pad slots!"

    # Verify NPUGraph capture/replay matches eager bit-for-bit.
    state_e = torch.randn((B + 2, HV, K, V), device="npu", dtype=torch.float32)
    state_g = state_e.clone()
    out_g_init = fused_sigmoid_gating_delta_rule_update(
        a_log=A_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=q,
        k=k,
        v=v,
        b=b,
        initial_state_source=state_g,
        initial_state_indices=indices,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
    )
    assert out_g_init.shape == (1, tot, HV, V)
    state_g.copy_(state_e)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_g = fused_sigmoid_gating_delta_rule_update(
            a_log=A_log,
            a=a,
            dt_bias=dt_bias,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=q,
            k=k,
            v=v,
            b=b,
            initial_state_source=state_g,
            initial_state_indices=indices,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
        )
    state_g.copy_(state_e)
    graph.replay()
    torch.npu.synchronize()

    out_e = fused_sigmoid_gating_delta_rule_update(
        a_log=A_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=q,
        k=k,
        v=v,
        b=b,
        initial_state_source=state_e,
        initial_state_indices=indices,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
    )
    torch.npu.synchronize()
    assert torch.equal(out_g, out_e)
    assert torch.equal(state_g, state_e)
    del graph
    torch.npu.empty_cache()
