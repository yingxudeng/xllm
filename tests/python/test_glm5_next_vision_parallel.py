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

import pytest
import torch

from xllm.python import distributed
from xllm.python.models.glm5_next_vl import Glm5NextVisionConfig, Glm5NextVisionModel, Glm5NextVLModel
from xllm.python.models.vision_parallel import (
    all_gather_variable_rows,
    data_parallel_encode,
    lpt_item_assignment,
)


def test_lpt_item_assignment_balances_largest_items_first():
    perm, counts, loads = lpt_item_assignment([10, 40, 20, 30, 5], num_ranks=2)
    assert sorted(perm) == [0, 1, 2, 3, 4]
    assert sum(counts) == 5
    # Rank 0 gets 40 + 10 + 5 = 55; rank 1 gets 30 + 20 = 50.
    assert sorted(loads) == [50, 55]

    with pytest.raises(ValueError, match="positive"):
        lpt_item_assignment([4], num_ranks=0)
    with pytest.raises(ValueError, match="negative"):
        lpt_item_assignment([4, -1], num_ranks=2)


def test_all_gather_variable_rows_trims_padding(monkeypatch):
    rank_tensors = [
        torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        torch.tensor([[7.0, 8.0]]),
        torch.empty((0, 2)),
    ]
    rows_per_rank = [3, 1, 0]

    def fake_tp_all_gather(local_rows: torch.Tensor, dim: int, world_size: int) -> torch.Tensor:
        assert dim == 0 and world_size == 3
        bucket = max(rows_per_rank)
        padded = []
        for t in rank_tensors:
            pad = bucket - t.shape[0]
            if pad:
                padded.append(torch.cat([t, torch.full((pad, 2), -99.0)], dim=0))
            else:
                padded.append(t)
        return torch.cat(padded, dim=0)

    monkeypatch.setattr(distributed, "tp_all_gather", fake_tp_all_gather)
    for r in range(3):
        gathered = all_gather_variable_rows(rank_tensors[r], rows_per_rank, rank=r, world_size=3)
        assert len(gathered) == 3
        for src in range(3):
            assert torch.equal(gathered[src], rank_tensors[src])


def test_glm5_vision_config_dp_vs_tp_topology():
    base = {"mm_hidden_size": 64, "mm_num_attention_heads": 4, "mm_projection_dim": 32}
    tp_cfg = Glm5NextVisionConfig.from_dict(base, {"tp_size": 4, "tp_rank": 2, "enable_mm_encoder_dp": False})
    assert tp_cfg.tp_size == 4
    assert tp_cfg.tp_rank == 2
    assert tp_cfg.encoder_dp_size == 1
    assert tp_cfg.encoder_dp_rank == 0

    dp_cfg = Glm5NextVisionConfig.from_dict(base, {"tp_size": 4, "tp_rank": 2, "enable_mm_encoder_dp": True})
    assert dp_cfg.tp_size == 1
    assert dp_cfg.tp_rank == 0
    assert dp_cfg.encoder_dp_size == 4
    assert dp_cfg.encoder_dp_rank == 2


@pytest.mark.parametrize("num_ranks", [2, 4])
@pytest.mark.parametrize(
    "grids_list",
    [
        [[1, 2, 2], [1, 4, 4], [1, 2, 4], [1, 4, 2], [1, 2, 2]],
        [[1, 4, 4]],  # fewer items than ranks -> idle ranks must skip tower & join gather
    ],
)
def test_glm5_next_vl_encode_data_parallel_matches_single_rank(monkeypatch, num_ranks, grids_list):
    torch.manual_seed(123)
    vcfg = Glm5NextVisionConfig(
        depth=1,
        hidden_size=32,
        num_heads=4,
        in_channels=3,
        patch_size=2,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=24,
        intermediate_size=48,
        projection_intermediate_size=48,
        swiglu_limit=10.0,
        tp_size=1,
        tp_rank=0,
    )
    ref_tower = Glm5NextVisionModel(vcfg).eval()
    patch_dim = vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size
    grid_thw = torch.tensor(grids_list, dtype=torch.int64)
    total_patches = int(grid_thw.prod(dim=-1).sum().item())
    pixel_values = torch.randn(total_patches, patch_dim, dtype=torch.float32)

    with torch.no_grad():
        expected = ref_tower(pixel_values, grid_thw)

    # Simulate all `num_ranks` workers running `_encode_data_parallel` with replicated weights.
    per_rank_padded: dict[int, torch.Tensor] = {}
    tower_calls_by_rank: dict[int, int] = {}

    def make_rank_wrapper(r: int):
        wrapper = object.__new__(Glm5NextVLModel)
        wrapper.vision_cfg = Glm5NextVisionConfig(
            **{**vcfg.__dict__, "encoder_dp_size": num_ranks, "encoder_dp_rank": r}
        )
        tower_calls_by_rank[r] = 0

        def counted_tower(pv: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
            tower_calls_by_rank[r] += 1
            return ref_tower(pv, g)

        wrapper.vision_model = counted_tower
        return wrapper

    # Phase 1: capture each rank's padded local contribution.
    wrappers = [make_rank_wrapper(r) for r in range(num_ranks)]
    for r, w in enumerate(wrappers):
        def capture_gather(local_rows: torch.Tensor, dim: int, world_size: int, _r=r) -> torch.Tensor:
            per_rank_padded[_r] = local_rows.clone()
            return local_rows.repeat(world_size, 1)

        monkeypatch.setattr(distributed, "tp_all_gather", capture_gather)
        with torch.no_grad():
            w.encode(pixel_values, grid_thw)

    # Idle ranks (when len(grids_list) < num_ranks) must skip the vision tower.
    if len(grids_list) < num_ranks:
        assert sum(1 for c in tower_calls_by_rank.values() if c == 0) == num_ranks - len(grids_list)

    # Phase 2: replay exact cross-rank AllGather and check bitwise parity on every rank.
    def full_gather(local_rows: torch.Tensor, dim: int, world_size: int) -> torch.Tensor:
        return torch.cat([per_rank_padded[src] for src in range(world_size)], dim=dim)

    monkeypatch.setattr(distributed, "tp_all_gather", full_gather)
    for w in wrappers:
        with torch.no_grad():
            actual = w.encode(pixel_values, grid_thw)
        assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_glm5_next_vl_encode_data_parallel_rejects_invalid_grids():
    vcfg = Glm5NextVisionConfig(
        depth=1,
        hidden_size=32,
        num_heads=4,
        out_hidden_size=24,
        intermediate_size=48,
        projection_intermediate_size=48,
        encoder_dp_size=2,
        encoder_dp_rank=0,
    )
    wrapper = object.__new__(Glm5NextVLModel)
    wrapper.vision_cfg = vcfg
    wrapper.vision_model = lambda pv, g: pv
    with pytest.raises(ValueError, match="divisible"):
        wrapper.encode(torch.zeros((3, 1)), torch.tensor([[1, 3, 2]]))
    with pytest.raises(ValueError, match="grids"):
        wrapper.encode(torch.zeros((3, 1)), torch.tensor([1, 2, 2]))
