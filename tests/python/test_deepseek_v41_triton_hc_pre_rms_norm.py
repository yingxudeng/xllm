"""Tests for DeepSeek-V4.1 fused Triton hc_pre + RMSNorm kernel."""

from __future__ import annotations

from unittest import mock

import pytest
import torch
import torch.nn as nn

from xllm.python.layers.layernorm import RMSNorm
from xllm.python.models import deepseek_v41 as ds41


def _ref_hc_pre_rms_norm(
    hidden: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    collapsed = torch.sum(pre_mix.unsqueeze(-1) * hidden.float(), dim=-2).to(hidden.dtype)
    cf = collapsed.float()
    return (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + eps)).to(hidden.dtype) * weight


def test_hc_pre_rms_norm_cpu_fallback() -> None:
    torch.manual_seed(0)
    hc = object.__new__(ds41.DeepseekV41HyperConnection)
    nn.Module.__init__(hc)
    norm = RMSNorm(64, 1e-6, dtype=torch.bfloat16, device=torch.device("cpu"))
    hidden = torch.randn(4, 4, 64, dtype=torch.bfloat16)
    pre_mix = torch.rand(4, 4, dtype=torch.float32)

    with (
        mock.patch.object(ds41, "_get_v41_triton_hc_pre_rms_norm") as spy,
        mock.patch.object(
            norm, "forward", side_effect=lambda c: _ref_hc_pre_rms_norm(hidden, pre_mix, norm.weight, 1e-6)
        ),
    ):
        out = ds41._hc_pre_rms_norm(hc, hidden, pre_mix, norm)
    spy.assert_not_called()
    assert out.shape == (4, 64)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_npu_triton_hc_pre_rms_norm_parity() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(42)
    hc = object.__new__(ds41.DeepseekV41HyperConnection)
    nn.Module.__init__(hc)

    for dtype in (torch.bfloat16, torch.float16):
        for hidden_size in (5120, 7168):
            norm = RMSNorm(hidden_size, 1e-6, dtype=dtype, device=device)
            with torch.no_grad():
                norm.weight.copy_(torch.randn(hidden_size, dtype=dtype, device=device))
            for num_tokens in (1, 8, 64):
                hidden = torch.randn(num_tokens, 4, hidden_size, dtype=dtype, device=device)
                pre_mix = torch.rand(num_tokens, 4, dtype=torch.float32, device=device)
                got = ds41._hc_pre_rms_norm(hc, hidden, pre_mix, norm)
                ref = norm(hc.hc_pre(hidden, pre_mix))
                cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
                assert cos >= 0.99999, f"low cosine {cos} for {dtype} H={hidden_size} T={num_tokens}"
                assert torch.allclose(got, ref, atol=2e-2, rtol=1e-2)

    # Empty batch returns cleanly without invoking kernel.
    norm0 = RMSNorm(5120, 1e-6, dtype=torch.bfloat16, device=device)
    empty_h = torch.empty(0, 4, 5120, dtype=torch.bfloat16, device=device)
    empty_p = torch.empty(0, 4, dtype=torch.float32, device=device)
    assert ds41._hc_pre_rms_norm(hc, empty_h, empty_p, norm0).shape == (0, 5120)
