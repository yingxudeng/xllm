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
"""Parity tests for fused Ascend Triton wide SFA-DCP sparse index remapping."""

from __future__ import annotations

import pytest
import torch

from xllm.python.attention.kv_shard_layout import KVShardLayout
from xllm.python.layers.sfa_dcp import _fill_wide_remap


def _ref_fill_wide_remap(
    *,
    out: torch.Tensor,
    packed_prefix: torch.Tensor,
    tail_slots: torch.Tensor,
    layout: KVShardLayout,
) -> None:
    index_topk = int(packed_prefix.shape[-1])
    owned_prefix = (packed_prefix >= 0).sum(dim=-1, keepdim=True)
    tail_offsets = owned_prefix + torch.arange(tail_slots.shape[-1], device=out.device)
    out.fill_(layout.INVALID_SLOT)
    out[..., :index_topk].copy_(packed_prefix)
    out.scatter_(-1, tail_offsets, layout.pack_owned_slots(tail_slots))


def test_fill_wide_remap_cpu_fallback() -> None:
    layout = KVShardLayout(physical_block_size=128, dcp_size=4, dcp_rank=2)
    raw = torch.tensor([[256, 257, -1, 512, 768, 769]], dtype=torch.int32)
    packed_prefix = layout.pack_owned_slots(raw)
    tail_slots = torch.tensor([[258, -1, 770]], dtype=torch.int32)
    out_got = torch.empty((1, 9), dtype=torch.int32)
    out_ref = torch.empty((1, 9), dtype=torch.int32)
    _fill_wide_remap(out=out_got, packed_prefix=packed_prefix, tail_slots=tail_slots, layout=layout)
    _ref_fill_wide_remap(out=out_ref, packed_prefix=packed_prefix, tail_slots=tail_slots, layout=layout)
    assert torch.equal(out_got, out_ref)


def test_fill_wide_remap_npu_bit_exact_and_fallbacks() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    for dcp_size, dcp_rank, pbs in ((4, 0, 128), (4, 1, 128), (8, 5, 64), (1, 0, 128), (3, 1, 128)):
        layout = KVShardLayout(physical_block_size=pbs, dcp_size=dcp_size, dcp_rank=dcp_rank)
        for dtype in (torch.int32, torch.int64):
            for shape_prefix, tail_w in (((1, 2048), 3), ((4, 2, 2048), 7), ((0, 2048), 3)):
                raw = torch.randint(-64, 16384, shape_prefix, device="npu", dtype=dtype)
                packed_prefix = layout.pack_owned_slots(raw)
                tail_slots = torch.randint(-16, 16384, (*shape_prefix[:-1], tail_w), device="npu", dtype=dtype)
                # Also exercise extreme all-invalid and full-prefix rows.
                if raw.ndim == 2 and raw.shape[0] > 0:
                    packed_prefix[0].fill_(layout.INVALID_SLOT)
                out_got = torch.full((*shape_prefix[:-1], 2048 + tail_w), 99, device="npu", dtype=dtype)
                out_ref = torch.full_like(out_got, 99)
                _fill_wide_remap(out=out_got, packed_prefix=packed_prefix, tail_slots=tail_slots, layout=layout)
                _ref_fill_wide_remap(out=out_ref, packed_prefix=packed_prefix, tail_slots=tail_slots, layout=layout)
                assert torch.equal(out_got, out_ref)
