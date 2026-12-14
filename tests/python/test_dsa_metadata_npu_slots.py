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
"""NPU parity tests for batched host block-table reads in DsaMetadataBuilder."""

from __future__ import annotations

import pytest
import torch

from xllm.python.attention.dsa_metadata import (
    DSA_CACHE_SLIDING_WINDOW,
    DSA_CACHE_TOKEN,
    READ_TABLE_LAYOUT_RIGHT_ALIGNED,
    READ_TABLE_LAYOUT_RING,
    DSACacheInfo,
    DSAGroupInfo,
    DsaMetadataBuilder,
)


def test_dsa_metadata_npu_matches_cpu_bit_exact() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    caches_info = [
        [
            DSACacheInfo(0, DSA_CACHE_TOKEN, 1, 128),
            DSACacheInfo(1, DSA_CACHE_TOKEN, 4, 128),
            DSACacheInfo(2, DSA_CACHE_SLIDING_WINDOW, 1, 128),
        ]
    ]
    group_infos = [
        DSAGroupInfo(DSA_CACHE_TOKEN, 1, 128),
        DSAGroupInfo(DSA_CACHE_TOKEN, 4, 128),
        DSAGroupInfo(DSA_CACHE_SLIDING_WINDOW, 1, 128),
    ]
    for layout in (READ_TABLE_LAYOUT_RING, READ_TABLE_LAYOUT_RIGHT_ALIGNED):
        builder = DsaMetadataBuilder(caches_info, group_infos, read_table_layout=layout)
        bt0 = torch.randint(-1, 200, (4, 16), dtype=torch.int32)
        bt1 = torch.randint(-1, 200, (4, 4), dtype=torch.int32)
        bt2 = torch.randint(-1, 200, (4, 8), dtype=torch.int32)
        kv_lens = [512, 1024, 130, 0]
        q_lens = [512, 64, 1, 0]
        pos_cpu = torch.arange(sum(q_lens), dtype=torch.int64)
        meta_cpu = builder.build([bt0, bt1, bt2], kv_lens, q_lens, pos_cpu, False, True)
        meta_npu = builder.build(
            [bt0.npu(), bt1.npu(), bt2.npu()],
            kv_lens,
            q_lens,
            pos_cpu.npu(),
            False,
            True,
        )
        for i in range(3):
            assert torch.equal(meta_cpu.block_tables[0][i], meta_npu.block_tables[0][i].cpu())
            assert torch.equal(meta_cpu.slot_mappings[0][i], meta_npu.slot_mappings[0][i].cpu())
