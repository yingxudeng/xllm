"""Tests for fused Ascend NPU Triton FP4 group-32 weight dequantization in DeepSeek-V4.1."""

from __future__ import annotations

import pytest
import torch

from xllm.python.models.deepseek_v41 import _FP4_NIBBLE_VALUES, dequant_fp4_group, ue8m0_to_scale


def _ref_dequant_fp4_group(weight_i8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    in_dim = 2 * weight_i8.size(-1)
    scale = ue8m0_to_scale(scale_u8)
    packed = weight_i8 if weight_i8.dtype == torch.uint8 else weight_i8.view(torch.uint8)
    table = torch.tensor(_FP4_NIBBLE_VALUES, dtype=torch.float32, device=packed.device)
    unpacked = torch.stack((table[(packed & 0x0F).to(torch.int64)], table[(packed >> 4).to(torch.int64)]), dim=-1)
    scale = scale.repeat_interleave(32, dim=-1)[..., :in_dim]
    return (unpacked.flatten(-2) * scale).to(torch.bfloat16)


def test_dequant_fp4_group_cpu() -> None:
    torch.manual_seed(0)
    w = torch.randint(0, 256, (8, 32), dtype=torch.uint8)
    s = torch.randint(110, 140, (8, 2), dtype=torch.uint8)
    assert torch.equal(dequant_fp4_group(w, s), _ref_dequant_fp4_group(w, s))


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_dequant_fp4_group_npu_triton_bit_exact() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(31)
    # Test all 256 packed byte combinations, edge scale s_u8=0/1/127/254, int8 & uint8 storage, 2D & 3D, and non-32 fallback.
    all_bytes = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8).view(16, 16)
    edge_scales = torch.tensor([0, 1, 64, 120, 127, 130, 200, 250] * 2, dtype=torch.uint8, device=device).view(16, 1)
    assert torch.equal(dequant_fp4_group(all_bytes, edge_scales), _ref_dequant_fp4_group(all_bytes, edge_scales))

    for shape, dtype in [
        ((256, 2560), torch.int8),
        ((4, 64, 256), torch.uint8),
        ((8, 24), torch.uint8),  # in_dim=48 (non-multiple of 32) fallback
    ]:
        w = (
            torch.randint(-128, 128, shape, dtype=torch.int8, device=device)
            if dtype == torch.int8
            else torch.randint(0, 256, shape, dtype=torch.uint8, device=device)
        )
        in_dim = 2 * shape[-1]
        s = torch.randint(110, 140, (*shape[:-1], (in_dim + 31) // 32), dtype=torch.uint8, device=device)
        got = dequant_fp4_group(w, s)
        ref = _ref_dequant_fp4_group(w, s)
        assert torch.equal(got, ref), f"Bit-exact mismatch for {shape} {dtype}"
