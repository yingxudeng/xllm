"""Tests for Qwen3.5 Ascend Triton fused gated shared expert addition."""

from __future__ import annotations

import pytest
import torch

from xllm.python.kernels_npu.triton.gated_shared_add import (
    supports_triton_gated_shared_add,
    triton_gated_shared_add,
)


def _ref_gated_shared_add(routed: torch.Tensor, shared: torch.Tensor, gate_logit: torch.Tensor) -> torch.Tensor:
    return routed + shared * torch.sigmoid(gate_logit)


def test_gated_shared_add_cpu_gate() -> None:
    routed = torch.randn(4, 2048, dtype=torch.bfloat16)
    shared = torch.randn(4, 2048, dtype=torch.bfloat16)
    gate = torch.randn(4, 1, dtype=torch.bfloat16)
    assert not supports_triton_gated_shared_add(routed, shared, gate, in_graph=True)
    assert not supports_triton_gated_shared_add(routed, shared, gate, in_graph=False)


def test_gated_shared_add_npu_triton_parity_and_gating() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU not available")

    device = torch.device("npu:0")
    torch.manual_seed(0)

    # Small batch: gated off in Eager, enabled in ACLGraph.
    r_small = torch.randn(8, 2048, dtype=torch.bfloat16, device=device)
    s_small = torch.randn(8, 2048, dtype=torch.bfloat16, device=device)
    g_small = torch.randn(8, 1, dtype=torch.bfloat16, device=device)
    assert not supports_triton_gated_shared_add(r_small, s_small, g_small, in_graph=False)
    assert supports_triton_gated_shared_add(r_small, s_small, g_small, in_graph=True)
    assert not supports_triton_gated_shared_add(r_small[:1], s_small[:1], g_small[:1], in_graph=True)
    r_big = torch.randn(1024, 2048, dtype=torch.bfloat16, device=device)
    s_big = torch.randn(1024, 2048, dtype=torch.bfloat16, device=device)
    g_big = torch.randn(1024, 1, dtype=torch.bfloat16, device=device)
    assert not supports_triton_gated_shared_add(r_big, s_big, g_big, in_graph=True)

    # Non-multiple of BLOCK_D (3072, 4096) and both BF16/FP16 parity.
    for dtype in (torch.bfloat16, torch.float16):
        for shape in ((1, 2048), (17, 3072), (64, 4096)):
            r = torch.randn(shape, dtype=dtype, device=device)
            s = torch.randn(shape, dtype=dtype, device=device)
            g = torch.randn(shape[0], 1, dtype=dtype, device=device)
            got = triton_gated_shared_add(r, s, g)
            ref = _ref_gated_shared_add(r, s, g)
            cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
            assert cos >= 0.99995, f"cos={cos} for {shape} {dtype}"
            assert torch.allclose(got.float(), ref.float(), atol=2e-2, rtol=2e-2)
