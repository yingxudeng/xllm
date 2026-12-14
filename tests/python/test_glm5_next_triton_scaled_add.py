"""Tests for GLM-5.3-Flash fused FP32 scaled-add Triton kernel."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

from xllm.python.models import glm5_next


def _ref_scaled_add_fp32(shared: torch.Tensor, routed: torch.Tensor, alpha: float) -> torch.Tensor:
    return torch.add(shared.float(), routed.float(), alpha=alpha).to(shared.dtype)


def test_scaled_add_fp32_cpu_and_threshold_gating() -> None:
    torch.manual_seed(0)
    shared = torch.randn(8, 64, dtype=torch.bfloat16)
    routed = torch.randn(8, 64, dtype=torch.bfloat16)
    out = glm5_next._scaled_add_fp32(shared, routed, 2.5)
    assert torch.equal(out, _ref_scaled_add_fp32(shared, routed, 2.5))

    # Small eager shapes must stay on the PyTorch path even when Triton is available.
    called = False

    def _fake_triton(x: torch.Tensor, y: torch.Tensor, alpha: float) -> torch.Tensor:
        nonlocal called
        called = True
        return _ref_scaled_add_fp32(x, y, alpha)

    with (
        mock.patch.object(glm5_next, "_get_scaled_add_triton", return_value=_fake_triton),
        mock.patch.object(glm5_next, "in_acl_graph", return_value=False),
    ):
        _ = glm5_next._scaled_add_fp32(shared, routed, 2.5)
    assert not called


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_npu_triton_scaled_add_fp32_bit_exact() -> None:
    from xllm.python.kernels_npu.triton.scaled_add import scaled_add_fp32_triton

    device = torch.device("npu:0")
    torch.manual_seed(42)

    # Direct kernel parity across BF16/FP16, shapes, and non-trivial scaling factors.
    for dtype in (torch.bfloat16, torch.float16):
        for rows, hidden in ((0, 6144), (1, 6144), (7, 6144), (64, 6144), (257, 6144)):
            shared = torch.randn(rows, hidden, device=device, dtype=dtype)
            routed = torch.randn(rows, hidden, device=device, dtype=dtype)
            for alpha in (1.0, 2.5, -0.375):
                got = scaled_add_fp32_triton(shared, routed, alpha)
                ref = _ref_scaled_add_fp32(shared, routed, alpha)
                assert torch.equal(got, ref), f"mismatch for {dtype} ({rows},{hidden}) alpha={alpha}"

    # Verify dispatch gating on real NPU: small eager -> PyTorch, graph -> Triton, large eager -> Triton.
    small_s = torch.randn(16, 6144, device=device, dtype=torch.bfloat16)
    small_r = torch.randn(16, 6144, device=device, dtype=torch.bfloat16)
    calls = []
    real_triton = scaled_add_fp32_triton

    def _spy(x: torch.Tensor, y: torch.Tensor, alpha: float) -> torch.Tensor:
        calls.append(x.numel())
        return real_triton(x, y, alpha)

    with mock.patch.object(glm5_next, "_get_scaled_add_triton", return_value=_spy):
        with mock.patch.object(glm5_next, "in_acl_graph", return_value=False):
            out_small = glm5_next._scaled_add_fp32(small_s, small_r, 2.5)
        assert calls == []
        assert torch.equal(out_small, _ref_scaled_add_fp32(small_s, small_r, 2.5))

        with mock.patch.object(glm5_next, "in_acl_graph", return_value=True):
            out_graph = glm5_next._scaled_add_fp32(small_s, small_r, 2.5)
        assert calls == [small_s.numel()]
        assert torch.equal(out_graph, _ref_scaled_add_fp32(small_s, small_r, 2.5))

        large_s = torch.randn(2048, 6144, device=device, dtype=torch.bfloat16)
        large_r = torch.randn(2048, 6144, device=device, dtype=torch.bfloat16)
        with mock.patch.object(glm5_next, "in_acl_graph", return_value=False):
            out_large = glm5_next._scaled_add_fp32(large_s, large_r, 2.5)
        assert calls == [small_s.numel(), large_s.numel()]
        assert torch.equal(out_large, _ref_scaled_add_fp32(large_s, large_r, 2.5))
