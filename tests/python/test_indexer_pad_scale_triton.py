# Copyright 2026 The xLLM Authors. All Rights Reserved.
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
# ==============================================================================
"""Tests for fused Ascend Triton indexer head-padding and FP16 weight scaling."""

from __future__ import annotations

import pytest
import torch

from xllm.python.kernels_npu.triton.indexer_pad_scale import fused_pad_indexer_inputs


def _npu_device() -> torch.device:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("NPU unavailable")
    return torch.device(f"npu:{torch_npu.npu.current_device()}")


def _reference(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    required_q_heads: int,
    weight_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pad_heads = required_q_heads - q.size(1)
    qs = q_scale.to(torch.float16)
    q_pad = torch.cat([q, torch.zeros((q.size(0), pad_heads, q.size(2)), dtype=q.dtype, device=q.device)], dim=1)
    qs_pad = torch.cat([qs, torch.zeros((qs.size(0), pad_heads), dtype=qs.dtype, device=qs.device)], dim=1)
    w_pad = torch.cat(
        [weights, torch.zeros((weights.size(0), pad_heads), dtype=weights.dtype, device=weights.device)], dim=1
    )
    return q_pad, qs_pad, (w_pad.float() * weight_scale).to(torch.float16)


@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "src_h,dst_h,head_dim,tokens",
    [
        (32, 64, 128, 1),
        (32, 64, 128, 64),
        (16, 64, 128, 17),
        (48, 64, 128, 256),
    ],
)
def test_fused_pad_indexer_inputs_exact(
    w_dtype: torch.dtype, src_h: int, dst_h: int, head_dim: int, tokens: int
) -> None:
    device = _npu_device()
    torch.manual_seed(7)
    q = torch.randint(-127, 128, (tokens, src_h, head_dim), dtype=torch.int8, device=device)
    qs = torch.randn((tokens, src_h), dtype=torch.float32, device=device)
    w = torch.randn((tokens, src_h), dtype=w_dtype, device=device)
    ws = (head_dim**-0.5) * (src_h**-0.5)

    got = fused_pad_indexer_inputs(q, qs, w, dst_h, ws)
    assert got is not None
    ref = _reference(q, qs, w, dst_h, ws)
    assert torch.equal(got[0], ref[0])
    assert torch.equal(got[1], ref[1])
    assert torch.allclose(got[2].float(), ref[2].float(), atol=1e-3, rtol=1e-3)
    assert torch.equal(got[0][:, src_h:], torch.zeros_like(got[0][:, src_h:]))
    assert torch.equal(got[1][:, src_h:], torch.zeros_like(got[1][:, src_h:]))
    assert torch.equal(got[2][:, src_h:], torch.zeros_like(got[2][:, src_h:]))


def test_fused_pad_indexer_inputs_empty_and_npu_graph() -> None:
    device = _npu_device()
    torch.manual_seed(19)
    ws = (128**-0.5) * (32**-0.5)

    # Empty batch
    empty = fused_pad_indexer_inputs(
        torch.empty((0, 32, 128), dtype=torch.int8, device=device),
        torch.empty((0, 32), dtype=torch.float32, device=device),
        torch.empty((0, 32), dtype=torch.bfloat16, device=device),
        64,
        ws,
    )
    assert empty is not None
    assert empty[0].shape == (0, 64, 128) and empty[1].shape == (0, 64) and empty[2].shape == (0, 64)

    # Fallback on CPU
    assert (
        fused_pad_indexer_inputs(
            torch.zeros((2, 32, 128), dtype=torch.int8),
            torch.zeros((2, 32), dtype=torch.float32),
            torch.zeros((2, 32), dtype=torch.bfloat16),
            64,
            ws,
        )
        is None
    )

    # NPUGraph capture & replay
    q = torch.randint(-127, 128, (32, 32, 128), dtype=torch.int8, device=device)
    qs = torch.randn((32, 32), dtype=torch.float32, device=device)
    w = torch.randn((32, 32), dtype=torch.bfloat16, device=device)
    _ = fused_pad_indexer_inputs(q, qs, w, 64, ws)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_g = fused_pad_indexer_inputs(q, qs, w, 64, ws)
    assert out_g is not None
    q.copy_(torch.randint(-127, 128, q.shape, dtype=torch.int8, device=device))
    qs.copy_(torch.randn_like(qs))
    w.copy_(torch.randn_like(w))
    graph.replay()
    torch.npu.synchronize()
    ref_g = _reference(q, qs, w, 64, ws)
    assert torch.equal(out_g[0], ref_g[0])
    assert torch.equal(out_g[1], ref_g[1])
    assert torch.equal(out_g[2], ref_g[2])
    del graph
    torch.npu.empty_cache()
