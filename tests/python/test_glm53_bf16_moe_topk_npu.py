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

"""Unit tests for NPU fused gate routing in Glm5NextMoE._topk."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

try:
    import torch_npu

    HAS_NPU = torch.npu.is_available()
except Exception:
    HAS_NPU = False

pytestmark = pytest.mark.skipif(not HAS_NPU, reason="Ascend NPU is required")


def _reference_topk(
    router_logits: torch.Tensor,
    bias: torch.Tensor,
    *,
    n_routed_experts: int,
    n_group: int,
    topk_group: int,
    num_experts_per_tok: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = router_logits.sigmoid()
    scores_for_choice = scores + bias
    group_scores = scores_for_choice.view(-1, n_group, n_routed_experts // n_group).topk(2, dim=-1)[0].sum(dim=-1)
    group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)
    score_mask = group_mask.unsqueeze(-1).expand(-1, n_group, n_routed_experts // n_group).reshape(-1, n_routed_experts)
    scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
    topk_indices = torch.topk(scores_for_choice, k=num_experts_per_tok, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(1, topk_indices)
    if norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    topk_weights = topk_weights * routed_scaling_factor
    return topk_weights, topk_indices


def _load_glm5_next_moe_class():
    import sys

    import xllm.python as xllm_py

    if not getattr(xllm_py, "_RUNTIME_INITIALIZED", False):
        fake_kernels = types.ModuleType("xllm.python.kernels")

        def _moe_gate_routing(
            gating_output: torch.Tensor,
            correction_bias: torch.Tensor | None,
            topk: int,
            topk_group: int,
            num_expert_groups: int,
            renormalize: bool,
            routed_scaling_factor: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if correction_bias is not None and correction_bias.dtype != gating_output.dtype:
                correction_bias = correction_bias.to(gating_output.dtype)
            w, ids, _ = torch_npu.npu_moe_gating_top_k(
                gating_output,
                k=topk,
                bias=correction_bias,
                k_group=topk_group,
                group_count=num_expert_groups,
                group_select_mode=1,
                renorm=1 if renormalize else 0,
                norm_type=1,
                out_flag=False,
                routed_scaling_factor=routed_scaling_factor,
                eps=1e-20,
            )
            return w, ids

        fake_kernels.moe_gate_routing = _moe_gate_routing
        sys.modules.setdefault("xllm.python.kernels", fake_kernels)
        xllm_py.kernels = fake_kernels
        if "xllm.python.distributed" not in sys.modules:
            fake_dist = types.ModuleType("xllm.python.distributed")
            sys.modules["xllm.python.distributed"] = fake_dist
            xllm_py.distributed = fake_dist
        xllm_py._RUNTIME_INITIALIZED = True

    from xllm.python.models.glm5_next import Glm5NextMoE

    return Glm5NextMoE


@pytest.mark.parametrize(
    ("num_tokens", "n_routed_experts", "n_group", "topk_group", "num_experts_per_tok", "norm_topk_prob"),
    [
        (1, 256, 8, 4, 8, True),
        (16, 256, 8, 4, 8, True),
        (64, 288, 9, 4, 8, True),
        (256, 288, 8, 4, 8, True),
        (8, 64, 1, 1, 6, True),
        (16, 256, 8, 4, 8, False),
    ],
)
def test_glm53_moe_topk_matches_reference(
    num_tokens: int,
    n_routed_experts: int,
    n_group: int,
    topk_group: int,
    num_experts_per_tok: int,
    norm_topk_prob: bool,
) -> None:
    Glm5NextMoE = _load_glm5_next_moe_class()
    device = torch.device("npu:0")
    torch.manual_seed(11)
    hidden_size = 128

    mod = Glm5NextMoE.__new__(Glm5NextMoE)
    nn.Module.__init__(mod)
    mod.cfg = types.SimpleNamespace(
        hidden_size=hidden_size,
        n_routed_experts=n_routed_experts,
        n_group=n_group,
        topk_group=topk_group,
        num_experts_per_tok=num_experts_per_tok,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=2.5,
    )
    mod.gate = nn.Linear(hidden_size, n_routed_experts, bias=False, dtype=torch.bfloat16, device=device)
    mod.register_buffer("e_score_correction_bias", torch.randn(n_routed_experts, dtype=torch.float32, device=device))

    hidden = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        logits, got_w, got_idx = mod._topk(hidden)
        ref_w, ref_idx = _reference_topk(
            logits,
            mod.e_score_correction_bias,
            n_routed_experts=n_routed_experts,
            n_group=n_group,
            topk_group=topk_group,
            num_experts_per_tok=num_experts_per_tok,
            norm_topk_prob=norm_topk_prob,
            routed_scaling_factor=2.5,
        )

    assert got_idx.dtype == torch.int64
    got_ord = got_idx.to(torch.float32).argsort(dim=-1)
    ref_ord = ref_idx.to(torch.float32).argsort(dim=-1)
    assert torch.equal(got_idx.gather(1, got_ord), ref_idx.gather(1, ref_ord))
    assert torch.allclose(got_w.gather(1, got_ord), ref_w.gather(1, ref_ord), atol=1e-6, rtol=1e-6)


def test_glm53_moe_topk_npu_graph() -> None:
    Glm5NextMoE = _load_glm5_next_moe_class()
    device = torch.device("npu:0")
    torch.manual_seed(5)
    hidden_size = 128
    n_routed_experts = 288

    mod = Glm5NextMoE.__new__(Glm5NextMoE)
    nn.Module.__init__(mod)
    mod.cfg = types.SimpleNamespace(
        hidden_size=hidden_size,
        n_routed_experts=n_routed_experts,
        n_group=9,
        topk_group=4,
        num_experts_per_tok=8,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )
    mod.gate = nn.Linear(hidden_size, n_routed_experts, bias=False, dtype=torch.bfloat16, device=device)
    mod.register_buffer("e_score_correction_bias", torch.randn(n_routed_experts, dtype=torch.float32, device=device))

    hidden = torch.randn(16, hidden_size, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        mod._topk(hidden)
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            logits, got_w, got_idx = mod._topk(hidden)

        hidden.copy_(torch.randn_like(hidden))
        g.replay()
        torch.npu.synchronize()

        ref_w, ref_idx = _reference_topk(
            logits,
            mod.e_score_correction_bias,
            n_routed_experts=n_routed_experts,
            n_group=9,
            topk_group=4,
            num_experts_per_tok=8,
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
        )
    got_ord = got_idx.to(torch.float32).argsort(dim=-1)
    ref_ord = ref_idx.to(torch.float32).argsort(dim=-1)
    assert torch.equal(got_idx.gather(1, got_ord), ref_idx.gather(1, ref_ord))
    assert torch.allclose(got_w.gather(1, got_ord), ref_w.gather(1, ref_ord), atol=1e-6, rtol=1e-6)
    del g
    torch.npu.empty_cache()
