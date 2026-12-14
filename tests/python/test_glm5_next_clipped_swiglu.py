"""Tests for GLM-5.3-Flash fused npu_clipped_swiglu in Glm5NextMLP and Glm5NextExperts."""

from __future__ import annotations

from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from xllm.python.models import glm5_next


def _ref_fp32_clipped_swiglu(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    gate = gate.float().clamp(min=None, max=limit)
    up = up.float().clamp(min=-limit, max=limit)
    return (F.silu(gate) * up).to(gate_up.dtype)


def test_glm5_clipped_swiglu_cpu_fallback() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 32, dtype=torch.bfloat16) * 5.0
    got = glm5_next._glm5_clipped_swiglu(x, 10.0)
    g, u = x.chunk(2, dim=-1)
    ref = F.silu(g.clamp(max=10.0)) * u.clamp(-10.0, 10.0)
    assert torch.equal(got, ref)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_glm5_clipped_swiglu_npu_parity_and_graph_gating() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(42)

    for dtype in (torch.bfloat16, torch.float16):
        x = torch.randn(16, 2 * 2048, device=device, dtype=dtype) * 8.0
        got = glm5_next._glm5_clipped_swiglu(x, 10.0)
        ref_fp32 = _ref_fp32_clipped_swiglu(x, 10.0)
        assert torch.equal(got, ref_fp32), f"mismatch for {dtype}"

    tiny = torch.randn(1, 2 * 2048, device=device, dtype=torch.bfloat16)
    with (
        mock.patch.object(glm5_next, "in_acl_graph", return_value=True),
        mock.patch.object(glm5_next.torch_npu, "npu_clipped_swiglu") as spy,
    ):
        _ = glm5_next._glm5_clipped_swiglu(tiny, 10.0)
    spy.assert_not_called()

    large = torch.randn(1, 2 * 3072, device=device, dtype=torch.bfloat16)
    with mock.patch.object(glm5_next, "in_acl_graph", return_value=True):
        got_large = glm5_next._glm5_clipped_swiglu(large, 10.0)
    assert torch.equal(got_large, _ref_fp32_clipped_swiglu(large, 10.0))
