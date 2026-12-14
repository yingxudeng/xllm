"""Tests for fused NPU clipped SwiGLU in DeepSeek-V3.2 / GLM-5.2 / DeepSeek-V4."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.models.deepseek_v32 import _swiglu_with_clamp


def _ref_clamped_swiglu(x: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    gate = gate.float().clamp_max(limit)
    up = up.float().clamp(min=-limit, max=limit)
    return (F.silu(gate) * up).to(x.dtype)


def test_swiglu_with_clamp_cpu_fallback() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 32, dtype=torch.bfloat16) * 5.0
    got = _swiglu_with_clamp(x, 7.0)
    ref = _ref_clamped_swiglu(x, 7.0)
    assert torch.equal(got, ref)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_npu_clipped_swiglu_bit_exact() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(42)

    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for limit in (5.0, 7.0, 10.0):
            x = torch.randn(32, 2 * 3072, device=device, dtype=dtype) * 10.0
            x[0] = 0.0
            x[1, :3072] = limit
            x[1, 3072:] = -limit
            x[2, :3072] = 100.0
            x[2, 3072:] = -100.0
            got = _swiglu_with_clamp(x, limit)
            ref = _ref_clamped_swiglu(x, limit)
            assert torch.equal(got, ref), f"mismatch for {dtype} limit={limit}"

    empty = torch.empty(0, 128, device=device, dtype=torch.bfloat16)
    assert _swiglu_with_clamp(empty, 7.0).shape == (0, 64)
