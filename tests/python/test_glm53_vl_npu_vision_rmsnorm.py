"""Tests for GLM-5.3-Flash VL native NPU VisionRMSNorm fast path."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.models.glm5_next_vl import VisionRMSNorm


def _ref_vision_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    input_dtype = x.dtype
    xf = x.to(torch.float32)
    variance = xf.pow(2).mean(-1, keepdim=True)
    return weight * (xf * torch.rsqrt(variance + eps)).to(input_dtype)


def test_vision_rms_norm_cpu_parity() -> None:
    torch.manual_seed(0)
    norm = VisionRMSNorm(128, eps=1e-6)
    norm.weight.data.normal_(mean=1.0, std=0.1)
    x = torch.randn(16, 128)
    assert torch.allclose(norm(x), _ref_vision_rms_norm(x, norm.weight, 1e-6), atol=1e-6, rtol=1e-6)


def test_vision_rms_norm_npu_parity_2d_and_strided_3d() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU not available")

    device = torch.device("npu:0")
    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        # 2D hidden norm (norm1 / norm2)
        norm_h = VisionRMSNorm(1536, eps=1e-6).to(device=device, dtype=dtype)
        norm_h.weight.data.normal_(mean=1.0, std=0.1)
        x2d = torch.randn(576, 1536, dtype=dtype, device=device)
        got = norm_h(x2d)
        ref = _ref_vision_rms_norm(x2d, norm_h.weight, 1e-6)
        cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos >= 0.99995, f"2D {dtype} cos={cos}"

        # 3D strided Q/K norm from qkv.permute(1, 0, 2, 3).unbind(0)
        for head_dim in (96, 128):
            norm_qk = VisionRMSNorm(head_dim, eps=1e-6).to(device=device, dtype=dtype)
            norm_qk.weight.data.normal_(mean=1.0, std=0.1)
            qkv = torch.randn(576, 3, 16, head_dim, dtype=dtype, device=device).permute(1, 0, 2, 3)
            q = qkv[0]
            got_q = norm_qk(q)
            ref_q = _ref_vision_rms_norm(q, norm_qk.weight, 1e-6)
            cos_q = F.cosine_similarity(got_q.float().flatten(), ref_q.float().flatten(), dim=0).item()
            assert cos_q >= 0.99995, f"3D {dtype} D={head_dim} cos={cos_q}"

        # Empty tensor & mixed dtype fallback
        empty = torch.empty((0, 1536), dtype=dtype, device=device)
        assert norm_h(empty).shape == (0, 1536)
