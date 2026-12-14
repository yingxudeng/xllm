"""Tests for DeepSeek-V4.1 Ascend Triton fused MoE top-k weight gather and normalization."""

from __future__ import annotations

import pytest
import torch

from xllm.python.kernels_npu.triton.moe_topk_norm import (
    supports_triton_moe_topk_gather_norm,
    triton_moe_topk_gather_norm,
)


def _ref_moe_topk_gather_norm(
    scores: torch.Tensor,
    indices: torch.Tensor,
    routed_scaling: float,
    *,
    norm_topk_prob: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    weights = scores.gather(1, indices)
    if norm_topk_prob and indices.shape[1] > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * routed_scaling
    return weights, indices.to(torch.int32)


def test_moe_topk_gather_norm_cpu_gate() -> None:
    scores = torch.rand(4, 256, dtype=torch.float32)
    indices = scores.topk(8, dim=-1).indices
    assert not supports_triton_moe_topk_gather_norm(scores, indices, in_graph=True)
    assert not supports_triton_moe_topk_gather_norm(scores, indices, in_graph=False)


def test_moe_topk_gather_norm_npu_triton_parity_and_gating() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU not available")

    device = torch.device("npu:0")
    torch.manual_seed(0)
    s0 = torch.rand(8, 256, dtype=torch.float32, device=device) + 0.1
    i0 = s0.topk(8, dim=-1).indices
    assert not supports_triton_moe_topk_gather_norm(s0, i0, in_graph=False)
    assert supports_triton_moe_topk_gather_norm(s0, i0, in_graph=True)
    s_big = torch.rand(1025, 256, dtype=torch.float32, device=device) + 0.1
    i_big = s_big.topk(8, dim=-1).indices
    assert not supports_triton_moe_topk_gather_norm(s_big, i_big, in_graph=True)
    # Non-power-of-two topk falls back cleanly.
    i_np2 = s0.topk(6, dim=-1).indices
    assert not supports_triton_moe_topk_gather_norm(s0, i_np2, in_graph=True)

    for num_tokens in (1, 8, 64, 256, 1024):
        for topk in (1, 4, 8):
            for norm_prob in (True, False):
                scores = torch.rand(num_tokens, 256, dtype=torch.float32, device=device) + 0.05
                indices = scores.topk(topk, dim=-1).indices
                w_got, i_got = triton_moe_topk_gather_norm(scores, indices, 2.5, norm_topk_prob=norm_prob)
                w_ref, i_ref = _ref_moe_topk_gather_norm(scores, indices, 2.5, norm_topk_prob=norm_prob)
                assert torch.equal(i_got, i_ref)
                assert torch.allclose(w_got, w_ref, atol=1e-6, rtol=1e-6)
