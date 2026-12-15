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

"""Unit tests for NPU Triton CSA2 candidate block selection and AICore top-k index picking."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.kernels_npu.triton.csa2_indexer import (
    npu_pick_sorted_topk_indices,
    triton_select_candidate_blocks,
)


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401

        return torch.npu.is_available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")


def _ref_select_candidate_blocks(
    score: torch.Tensor,
    compress_lens: torch.Tensor,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    width = score.size(-1)
    padded = F.pad(score, (0, -width % block_size), value=float("-inf"))
    blocks = padded.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = blocks.size(-1)
    last = torch.div(compress_lens - 1, block_size, rounding_mode="floor")
    blocks = blocks.masked_fill(
        torch.arange(num_blocks, device=score.device) == last.unsqueeze(-1),
        float("inf"),
    )
    top = blocks.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(blocks, dtype=torch.bool).scatter_(-1, top.indices, top.values > float("-inf"))
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def _ref_pick_sorted_topk(score: torch.Tensor, topk: int, offset: int) -> torch.Tensor:
    order = torch.argsort(score, dim=-1, descending=True, stable=True)
    idxs = order[..., :topk].sort(dim=-1).values
    finite = torch.isfinite(score.gather(-1, idxs))
    return torch.where(finite, idxs + offset, -1).to(torch.int32)


@pytest.mark.parametrize(
    ("num_rows", "width", "block_size", "topk_blocks", "include_zero_len"),
    [
        (1, 256, 64, 2, False),
        (17, 512, 64, 4, True),
        (32, 300, 64, 3, True),  # non-multiple width
        (16, 150, 48, 2, False),  # non-power-of-2 block_size
        (8, 128, 64, 8, False),  # topk_blocks >= num_blocks
    ],
)
def test_triton_select_candidate_blocks_matches_reference(
    num_rows: int,
    width: int,
    block_size: int,
    topk_blocks: int,
    include_zero_len: bool,
) -> None:
    torch.manual_seed(num_rows * 100 + width + block_size)
    score = torch.randn((num_rows, width), device="npu", dtype=torch.float32)
    vis = torch.randint(1, width + 1, (num_rows,), device="npu", dtype=torch.int64)
    if include_zero_len:
        vis[0] = 0
        vis[-1] = 1
    score.masked_fill_(torch.arange(width, device="npu") >= vis.unsqueeze(-1), float("-inf"))

    ref = _ref_select_candidate_blocks(score, vis, topk_blocks, block_size)
    out = triton_select_candidate_blocks(score, vis, topk_blocks, block_size)
    torch.npu.synchronize()
    assert out.dtype == torch.bool
    assert torch.equal(out, ref)


@pytest.mark.parametrize(
    ("num_rows", "width", "topk", "offset"),
    [
        (1, 512, 64, 1024),
        (16, 1024, 128, 2048),
        (32, 2048, 512, 512),
        (8, 256, 256, 0),
    ],
)
def test_npu_pick_sorted_topk_matches_reference(
    num_rows: int,
    width: int,
    topk: int,
    offset: int,
) -> None:
    torch.manual_seed(num_rows * 50 + width + topk)
    score = torch.randn((num_rows, width), device="npu", dtype=torch.float32)
    vis = torch.randint(0, width + 1, (num_rows,), device="npu", dtype=torch.int64)
    vis[0] = 0  # all -inf row -> all -1
    score.masked_fill_(torch.arange(width, device="npu") >= vis.unsqueeze(-1), float("-inf"))

    ref = _ref_pick_sorted_topk(score, topk, offset)
    out = npu_pick_sorted_topk_indices(score, topk, offset)
    torch.npu.synchronize()
    assert out.dtype == torch.int32
    assert torch.equal(out, ref)
