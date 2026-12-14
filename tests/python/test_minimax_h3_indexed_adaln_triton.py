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

"""Unit tests for Ascend Triton MiniMax-H3 indexed RMSNorm-AdaLN and gated residual."""

from __future__ import annotations

import pytest
import torch

from xllm.python.kernels_npu.triton.indexed_adaln import (
    triton_indexed_gated_res_adaln,
    triton_indexed_gated_residual,
    triton_indexed_rms_adaln,
)


def _ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight


def test_indexed_adaln_cpu_returns_none() -> None:
    x = torch.randn(1, 16, 128, dtype=torch.float32)
    b = torch.randn_like(x)
    idx = torch.randint(0, 3, (16,), dtype=torch.int64)
    w = torch.randn(128, dtype=torch.float32)
    s = torch.randn(3, 128, dtype=torch.float32)
    assert triton_indexed_rms_adaln(x, idx, s, s, w, 1e-6) is None
    assert triton_indexed_gated_res_adaln(x, b, idx, s, s, s, w, 1e-6) is None
    assert triton_indexed_gated_residual(x, b, idx, s) is None


def test_indexed_adaln_npu_matches_reference() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU not available")

    device = torch.device("npu:0")
    eps = 1e-6

    # Small sequence standalone gated residual returns None to avoid host dispatch regression.
    xs = torch.randn(1, 64, 5376, device=device, dtype=torch.bfloat16)
    bs = torch.randn_like(xs)
    is_ = torch.randint(0, 4, (64,), device=device, dtype=torch.int64)
    gs = torch.randn(4, 5376, device=device, dtype=torch.bfloat16)
    assert triton_indexed_gated_residual(xs, bs, is_, gs) is None

    for seq_len, hidden_dim in ((17, 192), (512, 5376), (8192, 5376)):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            if seq_len == 8192 and dtype != torch.bfloat16:
                continue
            x = torch.randn(1, seq_len, hidden_dim, device=device, dtype=dtype)
            branch = torch.randn_like(x)
            idx = torch.randint(0, 4, (seq_len,), device=device, dtype=torch.int64)
            w = torch.randn(hidden_dim, device=device, dtype=dtype)
            gate = torch.randn(4, hidden_dim, device=device, dtype=dtype)
            scale = torch.randn(4, hidden_dim, device=device, dtype=dtype)
            shift = torch.randn(4, hidden_dim, device=device, dtype=dtype)

            atol = 7e-2 if dtype == torch.bfloat16 else (1.5e-2 if dtype == torch.float16 else 1e-4)
            rtol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)

            ref_adaln = _ref_rmsnorm(x, w, eps) * (1 + scale.index_select(0, idx)) + shift.index_select(0, idx)
            got_adaln = triton_indexed_rms_adaln(x, idx, scale, shift, w, eps)
            assert got_adaln is not None
            torch.testing.assert_close(got_adaln, ref_adaln, atol=atol, rtol=rtol)
            assert (
                torch.nn.functional.cosine_similarity(
                    got_adaln.float().flatten(), ref_adaln.float().flatten(), dim=0
                ).item()
                > 0.99998
            )

            ref_h = x + gate.index_select(0, idx) * branch
            ref_mid = _ref_rmsnorm(ref_h, w, eps) * (1 + scale.index_select(0, idx)) + shift.index_select(0, idx)
            got_mid = triton_indexed_gated_res_adaln(x, branch, idx, gate, scale, shift, w, eps)
            assert got_mid is not None
            torch.testing.assert_close(got_mid[0], ref_h, atol=atol, rtol=rtol)
            torch.testing.assert_close(got_mid[1], ref_mid, atol=atol, rtol=rtol)
            assert (
                torch.nn.functional.cosine_similarity(
                    got_mid[1].float().flatten(), ref_mid.float().flatten(), dim=0
                ).item()
                > 0.99998
            )

            if seq_len * hidden_dim >= 32_000_000:
                got_res = triton_indexed_gated_residual(x, branch, idx, gate)
                assert got_res is not None
                torch.testing.assert_close(got_res, ref_h, atol=atol, rtol=rtol)
