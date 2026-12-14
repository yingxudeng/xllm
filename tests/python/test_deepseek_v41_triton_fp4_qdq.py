"""Tests for DeepSeek-V4.1 fused Triton FP4 activation QDQ kernels."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

from xllm.python.models import deepseek_v41 as ds41


def test_fp4_qdq_cpu_fallback_does_not_invoke_triton() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    with mock.patch.object(ds41, "_get_v41_triton_fp4_qdq") as spy:
        y8 = ds41.fp4_act_qdq_e8m0(x)
        y4 = ds41.fp4_act_qdq_e4m3_scale(x)
    spy.assert_not_called()
    assert y8.shape == x.shape and y8.dtype == x.dtype
    assert y4.shape == x.shape and y4.dtype == x.dtype


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_npu_triton_fp4_qdq_bit_exact_vs_cpu_golden() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(42)

    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        # Cover random values, zeros, tiny subnormals, E2M1 exact half-to-even midpoints,
        # and E4M3 scale exact midpoints.
        x_cpu = torch.randn(64, 128, dtype=dtype) * 3.0
        x_cpu[0] = 0.0
        x_cpu[1] = 1e-6
        x_cpu[2, :32] = torch.tensor(
            [
                0.0,
                0.25,
                0.5,
                0.75,
                1.0,
                1.25,
                1.5,
                1.75,
                2.0,
                2.5,
                3.0,
                3.5,
                4.0,
                5.0,
                6.0,
                12.0,
                -0.0,
                -0.25,
                -0.5,
                -0.75,
                -1.0,
                -1.25,
                -1.5,
                -1.75,
                -2.0,
                -2.5,
                -3.0,
                -3.5,
                -4.0,
                -5.0,
                -6.0,
                -12.0,
            ],
            dtype=dtype,
        )
        x_cpu[3, :16] = torch.tensor(
            [
                6.0 * (2.0**-10),
                6.0 * (2.0**-9),
                6.0 * (2.0**-7),
                6.0 * (2.0**-6),
                6.0 * 100.0,
                6.0 * 300.0,
                6.0 * 448.0,
                0.25,
                0.75,
                1.25,
                1.75,
                2.5,
                3.5,
                5.0,
                -3.5,
                -5.0,
            ],
            dtype=dtype,
        )

        ref_e8m0 = ds41.fp4_act_qdq_e8m0(x_cpu)
        got_e8m0 = ds41.fp4_act_qdq_e8m0(x_cpu.to(device)).cpu()
        assert torch.equal(got_e8m0, ref_e8m0), f"e8m0 mismatch for {dtype}"

        ref_e4m3 = ds41.fp4_act_qdq_e4m3_scale(x_cpu)
        got_e4m3 = ds41.fp4_act_qdq_e4m3_scale(x_cpu.to(device)).cpu()
        assert torch.equal(got_e4m3, ref_e4m3), f"e4m3 mismatch for {dtype}"

    # Verify 3-D q_idx shape [T, 64, 128] and empty tensors.
    q_cpu = torch.randn(3, 64, 128, dtype=torch.bfloat16)
    assert torch.equal(ds41.fp4_act_qdq_e8m0(q_cpu.to(device)).cpu(), ds41.fp4_act_qdq_e8m0(q_cpu))

    empty = torch.empty(0, 128, device=device, dtype=torch.bfloat16)
    assert ds41.fp4_act_qdq_e8m0(empty).shape == (0, 128)
    assert ds41.fp4_act_qdq_e4m3_scale(empty).shape == (0, 128)
