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
from unittest.mock import patch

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


def _ref_hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pre = torch.sigmoid(mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(mixes[:, hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
    comb = mixes[:, 2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult))
    comb = comb * hc_scale[2] + hc_base[2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult))
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=1, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=1, keepdim=True) + eps)
    return pre, post, comb


def test_cpu_fallback_parity() -> None:
    torch.manual_seed(0)
    mixes = torch.randn(5, 24, dtype=torch.float32)
    hc_scale = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32)

    pre, post, comb = ds41._hc_split_sinkhorn(mixes, hc_scale, hc_base, 4, 20, 1e-6)
    ref_pre, ref_post, ref_comb = _ref_hc_split_sinkhorn(mixes, hc_scale, hc_base, 4, 20, 1e-6)
    assert torch.equal(pre, ref_pre)
    assert torch.equal(post, ref_post)
    assert torch.equal(comb, ref_comb)

    hc = object.__new__(ds41.DeepseekV41HyperConnection)
    x = torch.randn(5, 4, 128, dtype=torch.bfloat16)
    out = hc.hc_pre(x, pre)
    ref_out = torch.sum(pre.unsqueeze(-1) * x.float(), dim=-2).to(x.dtype)
    assert torch.equal(out, ref_out)


@pytest.mark.skipif(not _has_npu_triton(), reason="Ascend NPU + Triton required")
def test_npu_triton_sinkhorn_and_hc_pre_parity_and_gating() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(42)

    for hc_mult in (2, 4):
        width = 2 * hc_mult + hc_mult * hc_mult
        hc_scale = torch.tensor([0.1, 0.15, 0.2], dtype=torch.float32, device=device)
        hc_base = torch.randn(width, dtype=torch.float32, device=device) * 0.2
        for sinkhorn_iters in (1, 5, 20):
            for num_tokens in (1, 7, 64, 256, 1024):
                mixes = torch.randn(num_tokens, width, dtype=torch.float32, device=device)
                pre, post, comb = ds41._hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, 1e-6)
                ref_pre, ref_post, ref_comb = _ref_hc_split_sinkhorn(
                    mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, 1e-6
                )
                assert (pre - ref_pre).abs().max().item() <= 1e-6
                assert (post - ref_post).abs().max().item() <= 1e-6
                assert (comb - ref_comb).abs().max().item() <= 1e-5

    # Empty batch falls back cleanly.
    empty_mixes = torch.empty((0, 24), dtype=torch.float32, device=device)
    hc_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    hc_base = torch.zeros(24, dtype=torch.float32, device=device)
    ep, eq, ec = ds41._hc_split_sinkhorn(empty_mixes, hc_scale, hc_base, 4, 20, 1e-6)
    assert ep.shape == (0, 4) and eq.shape == (0, 4) and ec.shape == (0, 4, 4)

    hc = object.__new__(ds41.DeepseekV41HyperConnection)

    # Eager gating: small T (< 256) stays on PyTorch path; large T (>= 256) and graph use Triton.
    calls: list[int] = []
    real_kernels = ds41._get_v41_triton_hc_kernels()
    assert real_kernels is not None
    real_sinkhorn, real_hc_pre = real_kernels

    def wrapped_hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        calls.append(x.shape[0])
        return real_hc_pre(x, pre_mix)

    with patch.object(ds41, "_get_v41_triton_hc_kernels", return_value=(real_sinkhorn, wrapped_hc_pre)):
        x_small = torch.randn(16, 4, 5120, dtype=torch.bfloat16, device=device)
        p_small = torch.randn(16, 4, dtype=torch.float32, device=device)
        _ = hc.hc_pre(x_small, p_small)
        assert calls == []

        with patch.object(ds41, "in_acl_graph", return_value=True):
            out_graph_gate = hc.hc_pre(x_small, p_small)
        assert calls == [16]
        ref_small = torch.sum(p_small.unsqueeze(-1) * x_small.float(), dim=-2).to(x_small.dtype)
        assert torch.equal(out_graph_gate, ref_small)

        for dtype in (torch.bfloat16, torch.float16):
            x_large = torch.randn(256, 4, 7168, dtype=dtype, device=device)
            p_large = torch.randn(256, 4, dtype=torch.float32, device=device)
            out_large = hc.hc_pre(x_large, p_large)
            ref_large = torch.sum(p_large.unsqueeze(-1) * x_large.float(), dim=-2).to(dtype)
            assert torch.equal(out_large, ref_large)
        assert calls == [16, 256, 256]
