"""Tests for fused Ascend NPU Triton DFlash2GroupedConv."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.layers.dflash2_grouped_conv import DFlash2GroupedConv


def _ref_convolve_fp32(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base_side: torch.Tensor,
    num_decode_tokens_per_req: int,
    group_size: int,
) -> torch.Tensor:
    num_tokens = hidden_states.size(0)
    taps = delta.size(1)
    num_groups = hidden_states.size(1) // group_size
    blocks = hidden_states.float().view(num_tokens, num_groups, group_size)
    coefficients = base_side.float().view(1, taps, num_groups, group_size) + delta.float().unsqueeze(-1)
    output = coefficients[:, 0] * blocks
    positions = torch.arange(num_tokens, dtype=torch.long, device=hidden_states.device) % num_decode_tokens_per_req
    for tap in range(1, min(taps, num_decode_tokens_per_req, num_tokens)):
        valid = positions[tap:].ge(tap).view(num_tokens - tap, 1, 1).to(torch.float32)
        output[tap:].add_(coefficients[tap:, tap] * blocks[:-tap] * valid)
    return output.flatten(start_dim=1).to(hidden_states.dtype)


def test_dflash2_grouped_conv_cpu() -> None:
    torch.manual_seed(0)
    conv = DFlash2GroupedConv(
        128,
        taps=4,
        group_size=32,
        num_decode_tokens_per_req=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    conv.base_kernel.data.normal_(std=0.2)
    x = torch.randn(16, 128, dtype=torch.float32)
    prepared, finish_coeff = conv.prepare(x)
    out = conv.finish(prepared, finish_coeff)
    assert prepared.shape == x.shape and out.shape == x.shape


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_dflash2_grouped_conv_npu_triton_parity() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(11)
    for B, K, H, taps, gsize, dtype in [
        (1, 8, 4096, 4, 64, torch.bfloat16),
        (4, 8, 5120, 4, 128, torch.bfloat16),
        (3, 4, 6144, 6, 128, torch.float16),
        (2, 8, 512, 3, 64, torch.float32),
        (1, 8, 384, 4, 96, torch.bfloat16),
    ]:
        conv = DFlash2GroupedConv(
            H,
            taps=taps,
            group_size=gsize,
            num_decode_tokens_per_req=K,
            dtype=dtype,
            device=device,
        )
        conv.base_kernel.data.normal_(std=0.1)
        conv.kernel_projection.weight.data.normal_(std=0.02)
        x = torch.randn(B * K, H, dtype=dtype, device=device) * 0.2

        coeffs = conv.kernel_projection(x).view(B * K, 2, taps, H // gsize)
        got_prep, finish_c = conv.prepare(x)
        ref_prep = _ref_convolve_fp32(x, coeffs[:, 0], conv.base_kernel[0], K, gsize)
        got_fin = conv.finish(got_prep, finish_c)
        ref_fin = _ref_convolve_fp32(got_prep, finish_c, conv.base_kernel[1], K, gsize)

        for got, ref in ((got_prep, ref_prep), (got_fin, ref_fin)):
            cos_sim = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
            assert cos_sim >= 0.99995, f"Low cos {cos_sim} for {(B, K, H, taps, gsize, dtype)}"
            if dtype == torch.float32:
                assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
            else:
                assert torch.allclose(got, ref, atol=2e-2, rtol=2e-2)
