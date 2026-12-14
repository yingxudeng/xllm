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
"""Bit-exact parity tests for Triton DCP local_seq_lens and expand_indexer_block_table."""

from __future__ import annotations

import pytest
import torch

from xllm.python.attention.kv_shard_layout import KVShardLayout


def _ref_local_seq_lens(layout: KVShardLayout, seq_lens: torch.Tensor) -> torch.Tensor:
    logical = layout.logical_block_size
    physical = layout.physical_block_size
    full_blocks = torch.div(seq_lens, logical, rounding_mode="floor")
    remainder = torch.remainder(seq_lens, logical)
    rank_start = layout.dcp_rank * physical
    owned = torch.clamp(remainder - rank_start, 0, physical)
    return full_blocks * physical + owned


def _ref_expand_bt(layout: KVShardLayout, bt: torch.Tensor) -> torch.Tensor:
    shard_offsets = torch.arange(layout.dcp_size, dtype=bt.dtype, device=bt.device)
    expanded = bt.unsqueeze(-1) * layout.dcp_size + shard_offsets
    expanded = torch.where(bt.unsqueeze(-1) >= 0, expanded, torch.full_like(expanded, -1))
    return expanded.flatten(start_dim=1).contiguous()


def test_dcp_block_table_cpu_fallback() -> None:
    layout = KVShardLayout(physical_block_size=128, dcp_size=4, dcp_rank=2)
    seq_lens = torch.tensor([0, 128, 255, 256, 384, 512, 1025], dtype=torch.int32)
    assert torch.equal(layout.local_seq_lens(seq_lens), _ref_local_seq_lens(layout, seq_lens))
    bt = torch.tensor([[-1, 0, 5], [2, -3, 7]], dtype=torch.int32)
    assert torch.equal(layout.expand_indexer_block_table(bt), _ref_expand_bt(layout, bt))
    with pytest.raises(ValueError, match="two-dimensional"):
        layout.expand_indexer_block_table(torch.zeros(4, dtype=torch.int32))


def test_dcp_block_table_triton_npu_parity() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    for dtype in (torch.int32, torch.int64):
        for pbs in (64, 128):
            for dcp_size in (1, 2, 3, 4, 8):
                for rank in (0, dcp_size - 1):
                    layout = KVShardLayout(physical_block_size=pbs, dcp_size=dcp_size, dcp_rank=rank)
                    seq_lens = torch.cat(
                        [
                            torch.tensor([-5, 0, pbs - 1, pbs, pbs * dcp_size], dtype=dtype, device="npu"),
                            torch.randint(0, 65536, (123,), dtype=dtype, device="npu"),
                        ]
                    )
                    out_sl = layout.local_seq_lens(seq_lens)
                    ref_sl = _ref_local_seq_lens(layout, seq_lens)
                    assert out_sl.dtype == ref_sl.dtype and torch.equal(out_sl, ref_sl)

                    # Empty tensor fallback
                    empty_sl = torch.empty((0,), dtype=dtype, device="npu")
                    assert torch.equal(layout.local_seq_lens(empty_sl), _ref_local_seq_lens(layout, empty_sl))

                    bt = torch.randint(-8, 4096, (17, 65), dtype=dtype, device="npu")
                    out_bt = layout.expand_indexer_block_table(bt)
                    ref_bt = _ref_expand_bt(layout, bt)
                    assert out_bt.dtype == ref_bt.dtype and torch.equal(out_bt, ref_bt)

                    # Non-contiguous slice + empty tensor fallback
                    bt_nc = bt[:, ::2]
                    assert torch.equal(layout.expand_indexer_block_table(bt_nc), _ref_expand_bt(layout, bt_nc))
                    empty_bt = torch.empty((0, 8), dtype=dtype, device="npu")
                    assert torch.equal(
                        layout.expand_indexer_block_table(empty_bt),
                        _ref_expand_bt(layout, empty_bt),
                    )
