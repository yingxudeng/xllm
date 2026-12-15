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
"""Regression tests for fused GLM-5.3 KPool tail scatter and masking on NPU."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.kernels_npu.triton.kpool_tail_scatter import finalize_kpool_fused_indices

try:
    import torch_npu
except ImportError:
    torch_npu = None

pytestmark = pytest.mark.skipif(
    torch_npu is None or not torch.npu.is_available(),
    reason="Ascend NPU required",
)


def _reference(
    indices: torch.Tensor,
    token_count: torch.Tensor,
    attention_mask: torch.Tensor,
    topk: int,
    rate: int,
    always_select_tail: bool,
) -> torch.Tensor:
    if always_select_tail and indices.shape[1] > 1:
        query_width = indices.shape[1]
        visible = (token_count[:, None] + torch.arange(1 - query_width, 1, device=indices.device)).clamp_min_(0)
        tail_start = torch.div(visible, rate, rounding_mode="floor") * rate
        offsets = torch.arange(rate - 1, device=indices.device)
        tail = tail_start[..., None] + offsets
        tail.masked_fill_(tail >= visible[..., None], -1)
        scored = F.pad(indices[..., :topk], (0, rate - 1), value=-1)
        destination = tail_start.clamp(max=topk)[..., None] + offsets
        out = scored.scatter_(-1, destination, tail.to(indices.dtype))
    else:
        output_width = topk + (rate - 1 if always_select_tail else 0)
        out = indices[..., :output_width]
    return out.masked_fill(~attention_mask[..., None], -1).long()


@pytest.mark.parametrize(
    "batch,query_width,topk,rate",
    [(1, 1, 2048, 16), (16, 1, 2048, 16), (8, 4, 2048, 16), (16, 8, 512, 16), (4, 4, 128, 4)],
)
@pytest.mark.parametrize("always_select_tail", [True, False])
def test_finalize_kpool_fused_indices_bit_exact(
    batch: int, query_width: int, topk: int, rate: int, always_select_tail: bool
) -> None:
    torch.manual_seed(91)
    indices = torch.randint(-1, 16384, (batch, query_width, topk + rate), device="npu", dtype=torch.int32)
    token_count = torch.randint(0, 16384, (batch,), device="npu", dtype=torch.int32)
    token_count[0] = 3  # short sequence where tail_start < topk
    if batch > 1:
        token_count[1] = 0  # empty sequence boundary
    attention_mask = torch.rand((batch, query_width), device="npu") > 0.2
    got = finalize_kpool_fused_indices(
        indices, token_count, attention_mask, topk, rate, always_select_tail=always_select_tail
    )
    ref = _reference(indices, token_count, attention_mask, topk, rate, always_select_tail)
    assert got is not None
    assert got.dtype == torch.int64
    assert torch.equal(got, ref)


def test_finalize_kpool_fused_indices_npu_graph() -> None:
    torch.manual_seed(92)
    batch, query_width, topk, rate = 16, 4, 2048, 16
    indices = torch.randint(-1, 8192, (batch, query_width, topk + rate), device="npu", dtype=torch.int32)
    token_count = torch.randint(0, 8192, (batch,), device="npu", dtype=torch.int32)
    attention_mask = torch.ones((batch, query_width), device="npu", dtype=torch.bool)
    attention_mask[-2:] = False

    _ = finalize_kpool_fused_indices(indices, token_count, attention_mask, topk, rate, always_select_tail=True)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_g = finalize_kpool_fused_indices(indices, token_count, attention_mask, topk, rate, always_select_tail=True)
    indices.copy_(torch.randint(-1, 8192, indices.shape, device="npu", dtype=torch.int32))
    token_count.copy_(torch.randint(0, 8192, token_count.shape, device="npu", dtype=torch.int32))
    graph.replay()
    torch.npu.synchronize()
    ref = _reference(indices, token_count, attention_mask, topk, rate, True)
    assert out_g is not None
    assert torch.equal(out_g, ref)
    del graph
    torch.npu.empty_cache()
