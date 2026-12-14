"""Tests for DeepSeek-OCR Ascend NPU ClipFeedForward QuickGELU and SAM LayerNorm2d."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.models.deepseek_ocr import ClipFeedForward, LayerNorm2d


def _ref_ln2d(ln: LayerNorm2d, x: torch.Tensor) -> torch.Tensor:
    u = x.mean(1, keepdim=True)
    s = (x - u).pow(2).mean(1, keepdim=True)
    x = (x - u) / torch.sqrt(s + ln.eps)
    return ln.weight[:, None, None] * x + ln.bias[:, None, None]


def _ref_clip_ff(ff: ClipFeedForward, x: torch.Tensor) -> torch.Tensor:
    hidden = ff.fc1(x)
    return ff.fc2(hidden * torch.sigmoid(1.702 * hidden))


def test_deepseek_ocr_cpu_parity() -> None:
    torch.manual_seed(0)
    ln = LayerNorm2d(32)
    x4 = torch.randn(2, 32, 8, 8)
    assert torch.allclose(ln(x4), _ref_ln2d(ln, x4), atol=1e-5, rtol=1e-5)

    ff = ClipFeedForward(32, 64)
    x3 = torch.randn(2, 16, 32)
    assert torch.allclose(ff(x3), _ref_clip_ff(ff, x3), atol=1e-5, rtol=1e-5)


def test_deepseek_ocr_npu_quick_gelu_and_layernorm2d_parity() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU not available")

    device = torch.device("npu:0")
    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        ln = LayerNorm2d(256).to(device=device, dtype=dtype)
        ln.weight.data.normal_(mean=1.0, std=0.1)
        ln.bias.data.normal_(std=0.1)
        x4 = torch.randn(2, 256, 32, 32, dtype=dtype, device=device)
        got_ln = ln(x4)
        ref_ln = _ref_ln2d(ln, x4)
        assert got_ln.shape == ref_ln.shape and got_ln.dtype == dtype
        cos_ln = F.cosine_similarity(got_ln.float().flatten(), ref_ln.float().flatten(), dim=0).item()
        assert cos_ln >= 0.9999, f"ln2d {dtype} cos={cos_ln}"

        ff = ClipFeedForward(1024, 4096).to(device=device, dtype=dtype)
        x3 = torch.randn(2, 257, 1024, dtype=dtype, device=device)
        got_ff = ff(x3)
        ref_ff = _ref_clip_ff(ff, x3)
        assert got_ff.shape == ref_ff.shape and got_ff.dtype == dtype
        cos_ff = F.cosine_similarity(got_ff.float().flatten(), ref_ff.float().flatten(), dim=0).item()
        assert cos_ff >= 0.9999, f"quick_gelu {dtype} cos={cos_ff}"
