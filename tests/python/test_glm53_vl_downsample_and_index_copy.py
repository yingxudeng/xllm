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
"""Parity tests for GLM-5.3-VL NPU linear downsample and index_copy_ scatter."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python.models.glm5_next_vl import Glm5NextVisionConfig, Glm5NextVisionModel, Glm5NextVLModel


class _DummyEmbedModel(nn.Module):
    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding.from_pretrained(table, freeze=True)


def _make_dummy_vlm(table: torch.Tensor, image_token_id: int = 99) -> Glm5NextVLModel:
    vlm = Glm5NextVLModel.__new__(Glm5NextVLModel)
    nn.Module.__init__(vlm)
    vlm.model = _DummyEmbedModel(table)
    vlm.image_token_id = image_token_id
    vlm.hidden_rotation = None
    return vlm


def test_downsample_and_scatter_cpu_parity() -> None:
    torch.manual_seed(0)
    table = torch.randn(128, 32)
    vlm = _make_dummy_vlm(table, image_token_id=99)
    ids = torch.tensor([1, 99, 5, 99, 7, 99])
    img = torch.randn(3, 32)
    out = vlm.get_input_embeddings(ids, image_embeds=img).input_embedding
    ref = table[ids].masked_scatter((ids == 99).unsqueeze(-1), img)
    assert torch.equal(out, ref)
    # Empty combined features should pass without writing
    out_empty = vlm.get_input_embeddings(torch.tensor([1, 2, 3]), image_embeds=torch.empty(0, 32)).input_embedding
    assert torch.equal(out_empty, table[torch.tensor([1, 2, 3])])


def test_downsample_and_scatter_npu_parity_and_storage_aliasing() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    cfg = Glm5NextVisionConfig(
        depth=0,
        hidden_size=64,
        out_hidden_size=96,
        intermediate_size=128,
        num_heads=4,
        spatial_merge_size=2,
    )
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        vm = Glm5NextVisionModel(cfg).to(device="npu", dtype=dtype)
        x = torch.randn(64 * 4, 64, device="npu", dtype=dtype)
        ref = vm.downsample(x.view(-1, 2, 2, 64).permute(0, 3, 1, 2)).view(-1, 96)

        w_2d = vm._get_downsample_linear_weight()
        assert w_2d.untyped_storage().data_ptr() == vm.downsample.weight.untyped_storage().data_ptr()
        out = F.linear(x.reshape(-1, 2 * 2 * 64), w_2d, vm.downsample.bias)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.9999, f"downsample dtype={dtype} cos={cos}"

        # In-place weight reload must invalidate and refresh linear weight view.
        new_w = torch.randn_like(vm.downsample.weight)
        with torch.no_grad():
            vm.downsample.weight.copy_(new_w)
        ref2 = vm.downsample(x.view(-1, 2, 2, 64).permute(0, 3, 1, 2)).view(-1, 96)
        out2 = F.linear(x.reshape(-1, 2 * 2 * 64), vm._get_downsample_linear_weight(), vm.downsample.bias)
        assert F.cosine_similarity(out2.float().flatten(), ref2.float().flatten(), dim=0).item() > 0.9999

        # Scatter parity on NPU
        table = torch.randn(128, 64, device="npu", dtype=dtype)
        vlm = _make_dummy_vlm(table, image_token_id=99)
        ids = torch.tensor([1, 99, 5, 99, 7, 99, 2, 99], device="npu", dtype=torch.long)
        img = torch.randn(4, 64, device="npu", dtype=dtype)
        got = vlm.get_input_embeddings(ids, image_embeds=img).input_embedding
        ref_sc = table[ids].masked_scatter((ids == 99).unsqueeze(-1), img)
        assert torch.equal(got, ref_sc)
