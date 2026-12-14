"""Tests for DeepSeek-V4.1 fused Triton MoE routing activation kernel."""

from __future__ import annotations

from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python.models import deepseek_v41 as ds41


def _make_stub_moe(n_experts: int, hidden: int, device: torch.device) -> ds41.DeepseekV41MoE:
    moe = object.__new__(ds41.DeepseekV41MoE)
    nn.Module.__init__(moe)
    moe.gate = nn.Linear(hidden, n_experts, bias=False, dtype=torch.bfloat16, device=device)
    moe.register_buffer("e_score_correction_bias", torch.randn(n_experts, dtype=torch.float32, device=device) * 0.1)
    moe.register_buffer("gate_bias_vl", torch.zeros(n_experts, dtype=torch.float32, device=device))
    moe.gate_bias_vl_loaded = False
    moe.image_token_id = -1
    return moe


def test_selection_logits_cpu_and_gating() -> None:
    torch.manual_seed(0)
    moe = _make_stub_moe(64, 32, torch.device("cpu"))
    x = torch.randn(16, 32, dtype=torch.bfloat16)
    with mock.patch.object(ds41, "_get_v41_triton_routing_act") as spy:
        sel, scores = moe._selection_logits(x, None)
    spy.assert_not_called()
    ref_scores = F.softplus(F.linear(x.float(), moe.gate.weight.float())).sqrt()
    assert torch.allclose(scores, ref_scores, atol=1e-6, rtol=1e-6)
    assert torch.allclose(sel, ref_scores + moe.e_score_correction_bias, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_npu_triton_moe_routing_activation_parity_and_gating() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(42)
    for n_experts in (256, 384):
        moe = _make_stub_moe(n_experts, 128, device)
        x = torch.randn(16, 128, dtype=torch.bfloat16, device=device) * 2.0

        with mock.patch.object(ds41, "_v41_in_acl_graph", return_value=False):
            ref_sel, ref_scores = moe._selection_logits(x, None)

        with mock.patch.object(ds41, "_v41_in_acl_graph", return_value=True):
            got_sel, got_scores = moe._selection_logits(x, None)

        assert torch.allclose(got_scores, ref_scores, atol=2e-4, rtol=1e-4)
        assert torch.allclose(got_sel, ref_sel, atol=2e-4, rtol=1e-4)

        # Small T < 8 stays on PyTorch even in ACLGraph to avoid launch floor.
        x_small = x[:4]
        with (
            mock.patch.object(ds41, "_v41_in_acl_graph", return_value=True),
            mock.patch.object(ds41, "_get_v41_triton_routing_act") as spy,
        ):
            _ = moe._selection_logits(x_small, None)
        spy.assert_not_called()
