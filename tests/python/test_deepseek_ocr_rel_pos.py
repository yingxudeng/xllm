"""Tests for DeepSeek-OCR decomposed relative position matmul optimization."""

from __future__ import annotations

import pytest
import torch

from xllm.python.models.deepseek_ocr import _add_decomposed_rel_pos, _get_rel_pos


def _ref_decomposed_rel_pos(
    q: torch.Tensor,
    rel_pos_h: torch.Tensor,
    rel_pos_w: torch.Tensor,
    q_size: tuple[int, int],
    k_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    q_h, q_w = q_size
    k_h, k_w = k_size
    rh = _get_rel_pos(q_h, k_h, rel_pos_h)
    rw = _get_rel_pos(q_w, k_w, rel_pos_w)
    bsz, _, dim = q.shape
    r_q = q.reshape(bsz, q_h, q_w, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, rh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, rw)
    return rel_h.reshape(bsz, q_h * q_w, k_h, 1), rel_w.reshape(bsz, q_h * q_w, 1, k_w)


def test_decomposed_rel_pos_cpu_parity() -> None:
    torch.manual_seed(0)
    q = torch.randn(4, 14 * 14, 64, dtype=torch.float32)
    rel_h = torch.randn(27, 64, dtype=torch.float32)
    rel_w = torch.randn(27, 64, dtype=torch.float32)
    got_h, got_w = _add_decomposed_rel_pos(q, rel_h, rel_w, (14, 14), (14, 14))
    ref_h, ref_w = _ref_decomposed_rel_pos(q, rel_h, rel_w, (14, 14), (14, 14))
    assert torch.allclose(got_h, ref_h, atol=1e-5, rtol=1e-5)
    assert torch.allclose(got_w, ref_w, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_decomposed_rel_pos_npu_parity() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(42)
    for bsz, h, w in ((12, 64, 64), (192, 14, 14), (48, 32, 32)):
        q = torch.randn(bsz, h * w, 64, device=device, dtype=torch.bfloat16)
        rel_h = torch.randn(2 * h - 1, 64, device=device, dtype=torch.bfloat16)
        rel_w = torch.randn(2 * w - 1, 64, device=device, dtype=torch.bfloat16)
        got_h, got_w = _add_decomposed_rel_pos(q, rel_h, rel_w, (h, w), (h, w))
        ref_h, ref_w = _ref_decomposed_rel_pos(q, rel_h, rel_w, (h, w), (h, w))
        assert torch.allclose(got_h, ref_h, atol=5e-2, rtol=1e-2)
        assert torch.allclose(got_w, ref_w, atol=5e-2, rtol=1e-2)
