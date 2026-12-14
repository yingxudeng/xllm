"""Tests for fused Ascend NPU Triton FP32 LayerNorm in Wan2.1-I2V."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.kernels_npu.triton.fp32_layer_norm import (
    supports_triton_fp32_layer_norm,
    triton_fp32_layer_norm,
)


def test_triton_fp32_layer_norm_gating_cpu() -> None:
    ln = torch.nn.LayerNorm(5120, eps=1e-6)
    x = torch.randn(1, 2048, 5120, dtype=torch.bfloat16)
    assert not supports_triton_fp32_layer_norm(x, ln)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_triton_fp32_layer_norm_npu_parity_and_threshold() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(0)

    for dtype in (torch.bfloat16, torch.float16):
        for affine in (True, False):
            ln = torch.nn.LayerNorm(5120, eps=1e-6, elementwise_affine=affine, dtype=torch.float32, device=device)
            if affine:
                ln.weight.data.normal_(mean=1.0, std=0.1)
                ln.bias.data.normal_(std=0.1)

            small = torch.randn(1, 1024, 5120, dtype=dtype, device=device)
            assert not supports_triton_fp32_layer_norm(small, ln)

            x = torch.randn(1, 2048, 5120, dtype=dtype, device=device)
            assert supports_triton_fp32_layer_norm(x, ln)
            got = triton_fp32_layer_norm(x, ln)
            ref = ln(x.float()).type_as(x)
            assert got.shape == ref.shape and got.dtype == ref.dtype
            cos_sim = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
            assert cos_sim >= 0.999999
            assert torch.allclose(got, ref, atol=2e-2, rtol=1e-2)
