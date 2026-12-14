# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import importlib.util

import pytest
import torch

from xllm.python.models import deepseek_v41 as ds41


def _has_npu_triton() -> bool:
    if importlib.util.find_spec("triton") is None:
        return False
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def test_fp8_act_qdq_cpu_known_values() -> None:
    x = torch.tensor([[448.0, 224.0, 1.0, 0.0, -448.0, 100.0, 0.5, 300.0] * 4])
    expected = torch.tensor([[448.0, 224.0, 1.0, 0.0, -448.0, 96.0, 0.5, 288.0] * 4])
    assert torch.equal(ds41.fp8_act_qdq(x), expected)


@pytest.mark.skipif(not _has_npu_triton(), reason="Ascend NPU + Triton required")
def test_npu_triton_fp8_act_qdq_matches_cpu_ieee_golden() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(0)

    # Known IEEE round-to-nearest-even ties (100.0 -> 96.0, 300.0 -> 288.0).
    x_known = torch.tensor([[448.0, 224.0, 1.0, 0.0, -448.0, 100.0, 0.5, 300.0] * 4], device=device)
    expected = torch.tensor([[448.0, 224.0, 1.0, 0.0, -448.0, 96.0, 0.5, 288.0] * 4], device=device)
    assert torch.equal(ds41.fp8_act_qdq(x_known), expected)

    # Empty batch falls back cleanly.
    empty = torch.empty((0, 512), dtype=torch.bfloat16, device=device)
    assert ds41.fp8_act_qdq(empty).shape == (0, 512)

    # Bit-exact parity against CPU IEEE-754 reference across BF16, FP16, FP32 and subnormals/zeros.
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for num_tokens in (1, 7, 64, 256):
            x_cpu = (torch.randn(num_tokens, 512) * 3.0).to(dtype)
            x_cpu[:, :5] = 0
            x_cpu[:, 5:10] = x_cpu[:, 5:10] * 1e-3
            ref_cpu = ds41.fp8_act_qdq(x_cpu)
            out_npu = ds41.fp8_act_qdq(x_cpu.to(device)).cpu()
            assert torch.equal(out_npu, ref_cpu), (
                f"mismatch for dtype={dtype}, T={num_tokens}: max_diff={(out_npu - ref_cpu).abs().max().item()}"
            )
