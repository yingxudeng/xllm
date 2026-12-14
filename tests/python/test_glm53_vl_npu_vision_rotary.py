"""Tests for GLM-5.3-Flash VL native NPU vision rotary embedding."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.models.glm5_next_vl import _apply_rotary_pos_emb_vision, _rotate_half


def _ref_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    oq, ok = q.dtype, k.dtype
    qf, kf = q.float(), k.float()
    cf, sf = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    return ((qf * cf) + (_rotate_half(qf) * sf)).to(oq), ((kf * cf) + (_rotate_half(kf) * sf)).to(ok)


def test_vision_rotary_cpu_parity() -> None:
    torch.manual_seed(0)
    q = torch.randn(16, 8, 96)
    k = torch.randn(16, 8, 96)
    cos = torch.randn(16, 96)
    sin = torch.randn(16, 96)
    qo, ko = _apply_rotary_pos_emb_vision(q, k, cos, sin)
    qr, kr = _ref_rotary(q, k, cos, sin)
    assert torch.allclose(qo, qr, atol=1e-6, rtol=1e-6)
    assert torch.allclose(ko, kr, atol=1e-6, rtol=1e-6)


def test_vision_rotary_npu_parity_all_dtypes_and_dims() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU not available")

    device = torch.device("npu:0")
    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for seq_len, heads, head_dim in ((256, 16, 96), (576, 16, 128), (64, 8, 64)):
            q = torch.randn(seq_len, heads, head_dim, dtype=dtype, device=device)
            k = torch.randn(seq_len, heads, head_dim, dtype=dtype, device=device)
            cos = torch.randn(seq_len, head_dim, dtype=torch.float32, device=device)
            sin = torch.randn(seq_len, head_dim, dtype=torch.float32, device=device)
            qo, ko = _apply_rotary_pos_emb_vision(q, k, cos, sin)
            qr, kr = _ref_rotary(q, k, cos, sin)
            assert qo.dtype == dtype and ko.dtype == dtype
            cos_q = F.cosine_similarity(qo.float().flatten(), qr.float().flatten(), dim=0).item()
            cos_k = F.cosine_similarity(ko.float().flatten(), kr.float().flatten(), dim=0).item()
            assert cos_q >= 0.99995 and cos_k >= 0.99995, f"{dtype} D={head_dim} cos=({cos_q}, {cos_k})"
