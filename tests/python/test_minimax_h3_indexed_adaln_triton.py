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
"""Tests for persistent multi-row MiniMax-H3 indexed AdaLN residual mean-square kernel."""

from __future__ import annotations

import pytest
import torch


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return bool(torch.npu.is_available())


def _reference_residual_mean_square(
    hidden: torch.Tensor,
    indices: torch.Tensor,
    gate: torch.Tensor | None,
    branch: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if gate is not None:
        assert branch is not None
        gathered_gate = gate.index_select(0, indices.to(torch.int64)).unsqueeze(0)
        prod = (gathered_gate.float() * branch.float()).to(torch.bfloat16)
        residual = (hidden.float() + prod.float()).to(torch.bfloat16)
    else:
        residual = hidden
    h32 = residual[0].float()
    # Match CANN's 3-chunk (2048+2048+1280) -> (32, 64) reduction tree exactly.
    padded = torch.zeros((h32.size(0), 6144), dtype=torch.float32, device=h32.device)
    padded[:, :5376] = h32
    sq = (padded[:, :2048].square() + padded[:, 2048:4096].square()) + padded[:, 4096:].square()
    means = sq.view(-1, 32, 64).sum(dim=1).sum(dim=1) * (1.0 / 5376)
    return residual, means


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize("has_gate", [True, False])
@pytest.mark.parametrize("tokens", [0, 1, 65, 1024, 2049, 4096, 8195])
def test_minimax_h3_residual_mean_square_matches_reference(has_gate: bool, tokens: int) -> None:
    from xllm_kernel.ops.normalization._triton.indexed_adaln import minimax_h3_residual_mean_square

    device = torch.device("npu:0")
    torch.manual_seed(tokens + int(has_gate))
    hidden = torch.randn((1, tokens, 5376), dtype=torch.bfloat16, device=device)
    indices = torch.randint(0, 32, (tokens,), dtype=torch.int32, device=device)
    gate = torch.randn((32, 5376), dtype=torch.bfloat16, device=device) if has_gate else None
    branch = torch.randn((1, tokens, 5376), dtype=torch.bfloat16, device=device) if has_gate else None

    got_res, got_means = minimax_h3_residual_mean_square(hidden, indices, gate, branch)
    if tokens == 0:
        assert got_res.shape == hidden.shape
        assert got_means.shape == (0,)
        return
    ref_res, ref_means = _reference_residual_mean_square(hidden, indices, gate, branch)
    assert torch.equal(got_res, ref_res)
    assert torch.allclose(got_means, ref_means, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize("tokens", [1027, 4101])
def test_minimax_h3_residual_mean_square_strided_and_graph(tokens: int) -> None:
    from xllm_kernel.ops.normalization._triton.indexed_adaln import minimax_h3_residual_mean_square

    device = torch.device("npu:0")
    torch.manual_seed(tokens)
    hidden = torch.randn((1, tokens, 5504), dtype=torch.bfloat16, device=device)[:, :, :5376]
    gate = torch.randn((16, 5504), dtype=torch.bfloat16, device=device)[:, :5376]
    branch = torch.randn((1, tokens, 5504), dtype=torch.bfloat16, device=device)[:, :, :5376]
    indices = torch.randint(0, 16, (tokens,), dtype=torch.int32, device=device)

    ref_res, ref_means = _reference_residual_mean_square(hidden, indices, gate, branch)
    _ = minimax_h3_residual_mean_square(hidden, indices, gate, branch)
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        got_res, got_means = minimax_h3_residual_mean_square(hidden, indices, gate, branch)
    torch.npu.synchronize()
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(got_res, ref_res)
    assert torch.allclose(got_means, ref_means, rtol=1e-6, atol=1e-6)
    del g, got_res, got_means
    torch.npu.empty_cache()
