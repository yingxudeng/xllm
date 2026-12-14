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
import torch.nn.functional as F

from xllm.python.model_loader import ParallelLoadContext
from xllm.python.models.qwen3_vl import Qwen3VLVisionConfig, Qwen3VLVisionTransformer


def _tiny_vision_cfg(dtype: torch.dtype = torch.float32) -> Qwen3VLVisionConfig:
    return Qwen3VLVisionConfig(
        deepstack_visual_indexes=(),
        depth=1,
        hidden_size=32,
        num_heads=4,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        intermediate_size=64,
        out_hidden_size=32,
        in_channels=3,
        hidden_act="gelu_pytorch_tanh",
        num_position_embeddings=16,
        dtype=dtype,
    )


def _reference_pos_embed_interpolate(vit: Qwen3VLVisionTransformer, grid_thw_list: list[list[int]]) -> torch.Tensor:
    num_grid = vit.num_grid_per_side
    m_size = vit.spatial_merge_size
    hidden_dim = vit.pos_embed.embedding_dim
    outputs = []
    for t, h, w in grid_thw_list:
        h_idxs = torch.linspace(0, num_grid - 1, h, dtype=torch.float32, device=vit.device)
        w_idxs = torch.linspace(0, num_grid - 1, w, dtype=torch.float32, device=vit.device)
        h_floor = h_idxs.to(torch.long)
        w_floor = w_idxs.to(torch.long)
        h_ceil = torch.clamp(h_floor + 1, max=num_grid - 1)
        w_ceil = torch.clamp(w_floor + 1, max=num_grid - 1)
        dh = h_idxs - h_floor
        dw = w_idxs - w_floor
        dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
        hf_grid, wf_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
        hc_grid, wc_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")
        w11 = dh_grid * dw_grid
        w10 = dh_grid - w11
        w01 = dw_grid - w11
        w00 = 1 - dh_grid - w01
        h_grid = torch.stack([hf_grid, hf_grid, hc_grid, hc_grid])
        w_grid = torch.stack([wf_grid, wc_grid, wf_grid, wc_grid])
        indices = (h_grid * num_grid + w_grid).reshape(4, -1)
        weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1)
        embeds = vit.pos_embed(indices) * weights.to(vit.pos_embed.weight.dtype)
        combined = embeds.sum(dim=0)
        combined = combined.reshape(h // m_size, m_size, w // m_size, m_size, hidden_dim)
        combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
        outputs.append(combined.expand(t, -1, -1).reshape(-1, hidden_dim))
    return torch.cat(outputs, dim=0)


def test_qwen3_vl_patch_embed_pos_and_rotary_caches_match_reference() -> None:
    torch.manual_seed(0)
    vit = Qwen3VLVisionTransformer(_tiny_vision_cfg(), torch.device("cpu"), ParallelLoadContext(0, 1))
    grid = [[1, 4, 6], [2, 6, 4]]

    expected_pos = _reference_pos_embed_interpolate(vit, grid)
    got_pos_1 = vit._fast_pos_embed_interpolate(grid)
    got_pos_2 = vit._fast_pos_embed_interpolate(grid)
    torch.testing.assert_close(got_pos_1, expected_pos, rtol=0.0, atol=0.0)
    torch.testing.assert_close(got_pos_2, expected_pos, rtol=0.0, atol=0.0)
    assert set(vit._pos_embed_cache.keys()) == {(4, 6), (6, 4)}

    cos1, sin1 = vit._compute_rot_pos_emb(grid)
    cos2, sin2 = vit._compute_rot_pos_emb(grid)
    torch.testing.assert_close(cos1, cos2, rtol=0.0, atol=0.0)
    torch.testing.assert_close(sin1, sin2, rtol=0.0, atol=0.0)
    assert set(vit._rotary_cache.keys()) == {(4, 6), (6, 4)}

    L = 1 * 4 * 6 + 2 * 6 * 4
    px = torch.randn(L, 3 * 2 * 2 * 2)
    ref_patch = vit.patch_embed(px.view(L, 3, 2, 2, 2)).view(L, vit.hidden_size)
    opt_patch = F.linear(px, vit.patch_embed.weight.reshape(vit.hidden_size, -1), vit.patch_embed.bias)
    torch.testing.assert_close(opt_patch, ref_patch, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="requires Ascend NPU")
def test_qwen3_vl_vit_optimizations_on_npu() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(7)
    vit = Qwen3VLVisionTransformer(_tiny_vision_cfg(torch.bfloat16), device, ParallelLoadContext(0, 1))
    grid = [[1, 8, 8], [2, 6, 8]]
    expected_pos = _reference_pos_embed_interpolate(vit, grid)
    got_pos = vit._fast_pos_embed_interpolate(grid)
    torch.testing.assert_close(got_pos, expected_pos, rtol=0.0, atol=0.0)
    cos1, sin1 = vit._compute_rot_pos_emb(grid)
    cos2, sin2 = vit._compute_rot_pos_emb(grid)
    torch.testing.assert_close(cos1, cos2, rtol=0.0, atol=0.0)
    torch.testing.assert_close(sin1, sin2, rtol=0.0, atol=0.0)
