"""Tests for fused Ascend NPU Triton NEOX rotate-half RoPE in apply_rotary_half."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.layers.rotary_embedding import apply_rotary_half, gather_half_rope_cos_sin


def _ref_rotary_half_fp32(x: torch.Tensor, half_cos: torch.Tensor, half_sin: torch.Tensor) -> torch.Tensor:
    cos = half_cos.float().unsqueeze(1)
    sin = half_sin.float().unsqueeze(1)
    half = half_cos.size(-1)
    x_f = x.float()
    x1 = x_f[..., :half]
    x2 = x_f[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


def test_apply_rotary_half_cpu_and_non_pow2_fallback() -> None:
    torch.manual_seed(0)
    for head_dim in (64, 96, 128):
        x = torch.randn(5, 8, head_dim, dtype=torch.float32)
        cache = torch.randn(16, head_dim, dtype=torch.float32)
        pos = torch.arange(5, dtype=torch.long)
        hc, hs = gather_half_rope_cos_sin(cache, pos)
        got = apply_rotary_half(x, hc, hs)
        ref = _ref_rotary_half_fp32(x, hc, hs)
        assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_apply_rotary_half_npu_triton_parity() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(42)
    cases = [
        (1, 1, 64, True, torch.bfloat16),
        (64, 1, 64, True, torch.bfloat16),
        (8, 32, 64, True, torch.bfloat16),
        (64, 32, 64, True, torch.float16),
        (17, 12, 128, False, torch.bfloat16),
        (32, 48, 128, False, torch.float32),
        (5, 4, 96, False, torch.bfloat16),  # non-pow2 fallback
        (0, 8, 64, False, torch.bfloat16),  # empty batch fallback
    ]
    for num_tokens, num_heads, head_dim, strided, dtype in cases:
        if strided:
            full = torch.randn(num_tokens, num_heads, 128 + head_dim, dtype=dtype, device=device)
            x = full[..., 128:]
        else:
            x = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype, device=device)
        cache = torch.randn(128, head_dim, dtype=dtype, device=device)
        pos = torch.arange(num_tokens, dtype=torch.long, device=device)
        hc, hs = gather_half_rope_cos_sin(cache, pos)

        got = apply_rotary_half(x, hc, hs)
        ref = _ref_rotary_half_fp32(x, hc, hs)
        assert got.shape == x.shape and got.dtype == x.dtype
        if num_tokens == 0:
            continue
        if dtype == torch.float32:
            assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)
        elif head_dim != 96:
            assert torch.equal(got, ref), f"Mismatch for {(num_tokens, num_heads, head_dim, strided, dtype)}"
        else:
            cos_sim = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
            assert cos_sim >= 0.9999
