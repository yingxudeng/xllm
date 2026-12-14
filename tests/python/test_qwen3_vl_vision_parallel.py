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

from __future__ import annotations

import pytest
import torch

from xllm.python import distributed
from xllm.python.model_loader import ParallelLoadContext
from xllm.python.models.qwen3_vl import (
    Qwen3VLVisionConfig,
    Qwen3VLVisionTransformer,
    encode_qwen3_vision_data_parallel,
)


def _tiny_vision_cfg(
    *,
    deepstack_indexes: list[int] | None = None,
    enable_mm_encoder_dp: bool = False,
    tp_size: int = 1,
    tp_rank: int = 0,
) -> Qwen3VLVisionConfig:
    return Qwen3VLVisionConfig.from_dict(
        {
            "mm_deepstack_visual_indexes": [0, 1] if deepstack_indexes is None else deepstack_indexes,
            "mm_num_hidden_layers": 2,
            "mm_hidden_size": 32,
            "mm_num_attention_heads": 4,
            "mm_patch_size": 2,
            "mm_temporal_patch_size": 2,
            "mm_spatial_merge_size": 2,
            "mm_intermediate_size": 64,
            "mm_projection_dim": 48,
            "mm_num_channels": 3,
            "mm_num_position_embeddings": 16,
            "torch_dtype": "float32",
        },
        {"tp_size": tp_size, "tp_rank": tp_rank, "enable_mm_encoder_dp": enable_mm_encoder_dp},
    )


def test_qwen3_vision_config_dp_replicates_tower_weights() -> None:
    cfg_tp = _tiny_vision_cfg(enable_mm_encoder_dp=False, tp_size=4, tp_rank=2)
    assert cfg_tp.encoder_dp_size == 1
    assert cfg_tp.encoder_dp_rank == 0
    assert cfg_tp.vision_parallel(ParallelLoadContext(2, 4)) == ParallelLoadContext(2, 4)

    cfg_dp = _tiny_vision_cfg(enable_mm_encoder_dp=True, tp_size=4, tp_rank=2)
    assert cfg_dp.encoder_dp_size == 4
    assert cfg_dp.encoder_dp_rank == 2
    assert cfg_dp.vision_parallel(ParallelLoadContext(2, 4)) == ParallelLoadContext(0, 1)


@pytest.mark.parametrize("deepstack_indexes", [[], [0, 1]])
@pytest.mark.parametrize("world_size", [2, 4])
def test_encode_qwen3_vision_dp_matches_single_rank_exactly(
    monkeypatch: pytest.MonkeyPatch,
    deepstack_indexes: list[int],
    world_size: int,
) -> None:
    torch.manual_seed(7)
    cfg = _tiny_vision_cfg(deepstack_indexes=deepstack_indexes, enable_mm_encoder_dp=True, tp_size=world_size)
    tower = Qwen3VLVisionTransformer(cfg, torch.device("cpu"), ParallelLoadContext(0, 1))
    with torch.no_grad():
        for param in tower.parameters():
            torch.nn.init.normal_(param, std=0.02)
    tower.eval()

    grid_thw = torch.tensor([[1, 2, 2], [1, 4, 4], [1, 2, 4]], dtype=torch.int64)
    patch_dim = 3 * 2 * 2 * 2
    total_patches = int(grid_thw.prod(dim=-1).sum().item())
    pixel_values = torch.randn(total_patches, patch_dim, dtype=torch.float32)

    with torch.no_grad():
        ref = tower(pixel_values, grid_thw)

        local_padded: list[torch.Tensor] = []

        def _capture_local_rank(rank: int) -> torch.Tensor:
            rank_cfg = _tiny_vision_cfg(
                deepstack_indexes=deepstack_indexes,
                enable_mm_encoder_dp=True,
                tp_size=world_size,
                tp_rank=rank,
            )
            captured: list[torch.Tensor] = []

            def _fake_all_gather(t: torch.Tensor, dim: int = 0, world_size: int = 1) -> torch.Tensor:
                captured.append(t.clone())
                return torch.cat([t] * world_size, dim=dim)

            monkeypatch.setattr(distributed, "tp_all_gather", _fake_all_gather)
            encode_qwen3_vision_data_parallel(tower, rank_cfg, pixel_values, grid_thw)
            assert len(captured) == 1
            return captured[0]

        for r in range(world_size):
            local_padded.append(_capture_local_rank(r))

        gathered_all = torch.cat(local_padded, dim=0)
        monkeypatch.setattr(distributed, "tp_all_gather", lambda _t, dim=0, world_size=1: gathered_all)

        for r in range(world_size):
            rank_cfg = _tiny_vision_cfg(
                deepstack_indexes=deepstack_indexes,
                enable_mm_encoder_dp=True,
                tp_size=world_size,
                tp_rank=r,
            )
            got = encode_qwen3_vision_data_parallel(tower, rank_cfg, pixel_values, grid_thw)
            assert torch.equal(got, ref)


def test_encode_qwen3_vision_dp_empty_and_validation() -> None:
    cfg = _tiny_vision_cfg(deepstack_indexes=[0, 1], enable_mm_encoder_dp=True, tp_size=2, tp_rank=0)
    tower = Qwen3VLVisionTransformer(cfg, torch.device("cpu"), ParallelLoadContext(0, 1))
    empty = encode_qwen3_vision_data_parallel(
        tower,
        cfg,
        torch.empty((0, 24), dtype=torch.float32),
        torch.empty((0, 3), dtype=torch.int64),
    )
    assert empty.shape == (0, 48 * 3)

    with pytest.raises(ValueError, match="divisible"):
        encode_qwen3_vision_data_parallel(
            tower,
            cfg,
            torch.zeros((9, 24), dtype=torch.float32),
            torch.tensor([[1, 3, 3]], dtype=torch.int64),
        )
