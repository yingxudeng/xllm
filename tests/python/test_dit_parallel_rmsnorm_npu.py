# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Parity tests for native npu_rms_norm fast path in DiT ParallelRMSNorm."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python.dit.parallel import ParallelRMSNorm, TensorParallel


def _make_norm(dim: int, *, tp_size: int = 1, dtype: torch.dtype = torch.float32, device: str = "cpu"):
    base = nn.RMSNorm(dim, eps=1e-6)
    group = TensorParallel(rank=0, size=tp_size, reduce=lambda x: x, gather=lambda x: x)
    norm = ParallelRMSNorm(base, group)
    norm.weight = nn.Parameter(torch.randn(dim // tp_size, dtype=dtype, device=device), requires_grad=False)
    return norm


def _ref_prms(states: torch.Tensor, weight: torch.Tensor, eps: float, tp_size: int) -> torch.Tensor:
    values = states.float()
    variance = values.square().mean(dim=-1, keepdim=True) / tp_size
    normalized = values * torch.rsqrt(variance + eps)
    return (normalized * weight.float()).to(states.dtype)


def test_dit_parallel_rmsnorm_cpu_fallback() -> None:
    torch.manual_seed(0)
    norm = _make_norm(128, tp_size=1, dtype=torch.float32, device="cpu")
    x = torch.randn(1, 32, 128, dtype=torch.float32)
    assert torch.equal(norm(x), _ref_prms(x, norm.weight, 1e-6, 1))


def test_dit_parallel_rmsnorm_npu_parity() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for dim in (1280, 5120):
            norm = _make_norm(dim, tp_size=1, dtype=dtype, device="npu")
            x = torch.randn(1, 256, dim, dtype=dtype, device="npu")
            out = norm(x)
            ref = _ref_prms(x, norm.weight, 1e-6, 1)
            assert out.shape == ref.shape and out.dtype == ref.dtype
            cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
            assert cos > 0.9999, f"dtype={dtype} dim={dim} cos={cos}"

    # TP > 1 and mixed-dtype fallbacks keep exact reference behavior
    norm_tp2 = _make_norm(256, tp_size=2, dtype=torch.bfloat16, device="npu")
    x_tp2 = torch.randn(1, 32, 128, dtype=torch.bfloat16, device="npu")
    assert torch.equal(norm_tp2(x_tp2), _ref_prms(x_tp2, norm_tp2.weight, 1e-6, 2))

    norm_mixed = _make_norm(128, tp_size=1, dtype=torch.float32, device="npu")
    x_bf16 = torch.randn(1, 32, 128, dtype=torch.bfloat16, device="npu")
    out_mixed = norm_mixed(x_bf16)
    assert out_mixed.dtype == torch.bfloat16
    assert torch.equal(out_mixed, _ref_prms(x_bf16, norm_mixed.weight, 1e-6, 1))
