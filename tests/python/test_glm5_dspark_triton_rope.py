"""Tests for fused Ascend NPU Triton interleaved RoPE in GLM-5 DSpark."""

from __future__ import annotations

import pytest
import torch

from xllm.python.models.glm5_dspark import _apply_rope


def _ref_interleaved_rope_fp32(value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    pairs = value.float().reshape(*value.shape[:-1], value.size(-1) // 2, 2)
    first, second = pairs.unbind(-1)
    cos_f, sin_f = cos.float().unsqueeze(1), sin.float().unsqueeze(1)
    return (
        torch.stack((first * cos_f - second * sin_f, second * cos_f + first * sin_f), dim=-1)
        .flatten(-2)
        .to(value.dtype)
    )


def test_glm5_dspark_interleaved_rope_cpu() -> None:
    torch.manual_seed(0)
    x = torch.randn(6, 16, 64, dtype=torch.float32)
    cos = torch.randn(6, 32, dtype=torch.float32)
    sin = torch.randn(6, 32, dtype=torch.float32)
    got = _apply_rope(x, cos, sin, interleaved=True)
    ref = _ref_interleaved_rope_fp32(x, cos, sin)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_glm5_dspark_interleaved_rope_npu_parity() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(7)
    for num_tokens, num_heads, head_dim, strided, dtype in [
        (1, 1, 64, True, torch.bfloat16),
        (64, 1, 64, True, torch.bfloat16),
        (16, 16, 64, True, torch.bfloat16),
        (64, 32, 64, True, torch.float16),
        (12, 8, 128, False, torch.float32),
        (0, 16, 64, False, torch.bfloat16),
    ]:
        if strided:
            full = torch.randn(num_tokens, num_heads, 192 + head_dim, dtype=dtype, device=device)
            x = full[..., 192:]
        else:
            x = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype, device=device)
        cache = torch.randn(max(num_tokens, 1), head_dim, dtype=dtype, device=device)
        cos = cache[:num_tokens, : head_dim // 2]
        sin = cache[:num_tokens, head_dim // 2 :]
        got = _apply_rope(x, cos, sin, interleaved=True)
        ref = _ref_interleaved_rope_fp32(x, cos, sin)
        assert got.shape == x.shape and got.dtype == x.dtype
        if num_tokens == 0:
            continue
        if dtype == torch.float32:
            assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)
        else:
            assert torch.equal(got, ref), f"Mismatch for {(num_tokens, num_heads, head_dim, strided, dtype)}"
