"""Tests for fused Ascend NPU Triton KdaForgetGate.gate_from_raw."""

from __future__ import annotations

from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from xllm.python.layers import kda


def _ref_gate_from_raw(gate: kda.KdaForgetGate, raw: torch.Tensor) -> torch.Tensor:
    g = raw.float() + gate.dt_bias.view(1, 1, gate.num_heads, gate.head_dim)
    decay_rate = torch.exp(gate.A_log.view(1, 1, gate.num_heads, 1))
    if gate.safe_gate_lower_bound is not None:
        return gate.safe_gate_lower_bound * torch.sigmoid(decay_rate * g)
    return -decay_rate * F.softplus(g)


def test_kda_forget_gate_cpu() -> None:
    torch.manual_seed(0)
    for lb in (-5.0, None):
        gate = kda.KdaForgetGate(head_dim=64, num_heads=8, lower_bound=lb)
        gate.dt_bias.data.normal_(std=0.2)
        gate.A_log.data.normal_(std=0.2)
        raw = torch.randn(1, 4, 8, 64, dtype=torch.bfloat16)
        got = gate.gate_from_raw(raw)
        ref = _ref_gate_from_raw(gate, raw)
        assert torch.equal(got, ref)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_kda_forget_gate_npu_triton_parity_and_gating() -> None:
    from xllm.python.kernels_npu.triton.kda_forget_gate import supports_triton_kda_forget_gate

    device = torch.device("npu:0")
    torch.manual_seed(19)
    for lb in (-5.0, None):
        gate = kda.KdaForgetGate(head_dim=128, num_heads=32, lower_bound=lb).to(device)
        gate.dt_bias.data.normal_(std=0.2)
        gate.A_log.data.normal_(std=0.2)

        small = torch.randn(1, 16, 32, 128, dtype=torch.bfloat16, device=device)
        assert not supports_triton_kda_forget_gate(small, gate.dt_bias, gate.A_log, lb, in_graph=False)
        assert supports_triton_kda_forget_gate(small, gate.dt_bias, gate.A_log, lb, in_graph=True)

        with mock.patch("xllm.python.model_executor.forward_context.in_acl_graph", return_value=True):
            # Force re-lookup to pick up patched in_acl_graph cleanly
            kda._TRITON_KDA_FORGET_GATE_CHECKED = False
            got_small = gate.gate_from_raw(small)
            assert kda._TRITON_KDA_FORGET_GATE is not None
            ref_small = _ref_gate_from_raw(gate, small)
            assert got_small.dtype == torch.float32
            assert torch.allclose(got_small, ref_small, atol=1e-5, rtol=1e-5)

        large = torch.randn(1, 2048, 32, 128, dtype=torch.bfloat16, device=device)
        assert supports_triton_kda_forget_gate(large, gate.dt_bias, gate.A_log, lb, in_graph=False)
        kda._TRITON_KDA_FORGET_GATE_CHECKED = False
        got_large = gate.gate_from_raw(large)
        ref_large = _ref_gate_from_raw(gate, large)
        assert torch.allclose(got_large, ref_large, atol=1e-5, rtol=1e-5)
