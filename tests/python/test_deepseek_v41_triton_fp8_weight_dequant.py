"""Tests for DeepSeek-V4.1 Ascend Triton FP8 block weight dequantization."""

from __future__ import annotations

import pytest
import torch

from xllm.python.models.deepseek_v41 import dequant_fp8_block
from xllm.python.models.deepseek_v41_engram import _e4m3_to_float, ue8m0_to_scale


def _ref_dequant_fp8_block(weight_e4m3: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    out_dim, in_dim = weight_e4m3.shape
    scale = ue8m0_to_scale(scale_u8)
    scale = scale.repeat_interleave(32, dim=0)
    scale = scale.repeat_interleave(32, dim=1)[:out_dim, :in_dim]
    return (_e4m3_to_float(weight_e4m3) * scale).to(torch.bfloat16)


def test_fp8_dequant_cpu_and_invalid_scale_validation() -> None:
    torch.manual_seed(0)
    weight = torch.randint(0, 127, (35, 97), dtype=torch.uint8)
    scale = torch.randint(115, 135, (2, 4), dtype=torch.uint8)
    assert torch.equal(dequant_fp8_block(weight, scale), _ref_dequant_fp8_block(weight, scale))

    bad_scale = scale.clone()
    bad_scale[0, 0] = 255
    with pytest.raises(ValueError):
        dequant_fp8_block(weight, bad_scale)


def test_fp8_dequant_npu_triton_parity_exhaustive_and_unaligned() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU not available")

    device = torch.device("npu:0")
    all_bytes = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8)
    w_all = all_bytes.repeat(4).view(32, 32)
    for scale_val in (0, 1, 120, 127, 135, 240):
        s = torch.full((1, 1), scale_val, dtype=torch.uint8, device=device)
        got = dequant_fp8_block(w_all, s)
        ref = _ref_dequant_fp8_block(w_all, s)
        nan_mask = torch.isnan(ref)
        assert torch.equal(torch.isnan(got), nan_mask)
        assert torch.equal(got[~nan_mask].view(torch.uint16), ref[~nan_mask].view(torch.uint16))

    torch.manual_seed(7)
    for shape in ((35, 97), (256, 512), (2048, 5120)):
        out_dim, in_dim = shape
        w = torch.randint(0, 127, shape, dtype=torch.uint8, device=device)
        s = torch.randint(110, 140, ((out_dim + 31) // 32, (in_dim + 31) // 32), dtype=torch.uint8, device=device)
        assert torch.equal(dequant_fp8_block(w, s), _ref_dequant_fp8_block(w, s))
        assert torch.equal(dequant_fp8_block(w.view(torch.int8), s), _ref_dequant_fp8_block(w.view(torch.int8), s))

    bad_s = torch.full((1, 1), 255, dtype=torch.uint8, device=device)
    with pytest.raises(ValueError):
        dequant_fp8_block(w_all, bad_s)
