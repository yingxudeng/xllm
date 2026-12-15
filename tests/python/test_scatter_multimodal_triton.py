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
"""Tests for fused Ascend Triton multimodal + deepstack scatter."""

from __future__ import annotations

import pytest
import torch

from xllm.python.kernels_npu.triton.scatter_multimodal import fused_scatter_multimodal


def _npu_device() -> torch.device:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("NPU unavailable")
    return torch.device(f"npu:{torch_npu.npu.current_device()}")


def _ref_scatter(
    inputs_embeds: torch.Tensor,
    deepstack_acc: torch.Tensor | None,
    embeds: torch.Tensor,
    mask: torch.Tensor,
    visual_dim: int,
    num_level: int,
) -> None:
    if num_level > 0:
        main, multiscale = torch.split(embeds, [visual_dim, visual_dim * num_level], dim=-1)
    else:
        main = embeds
        multiscale = None
    inputs_embeds[mask] = main.to(inputs_embeds.dtype)
    if multiscale is not None:
        assert deepstack_acc is not None
        deepstack_acc[mask] = multiscale.to(deepstack_acc.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "num_tokens,num_mm,visual_dim,num_level",
    [
        (64, 17, 1536, 3),
        (512, 256, 2048, 3),
        (1024, 512, 3584, 3),
        (512, 128, 4096, 0),
    ],
)
def test_fused_scatter_multimodal_exact(
    dtype: torch.dtype, num_tokens: int, num_mm: int, visual_dim: int, num_level: int
) -> None:
    device = _npu_device()
    torch.manual_seed(11)
    mask = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    mask[torch.randperm(num_tokens, device=device)[:num_mm]] = True
    embeds = torch.randn((num_mm, visual_dim * (1 + num_level)), dtype=dtype, device=device)
    ref_in = torch.randn((num_tokens, visual_dim), dtype=dtype, device=device)
    got_in = ref_in.clone()
    ref_ds = torch.zeros((num_tokens, visual_dim * num_level), dtype=dtype, device=device) if num_level > 0 else None
    got_ds = ref_ds.clone() if ref_ds is not None else None

    _ref_scatter(ref_in, ref_ds, embeds, mask, visual_dim, num_level)
    ok = fused_scatter_multimodal(got_in, got_ds, embeds, mask, visual_dim, num_level)
    assert ok
    assert torch.equal(got_in, ref_in)
    if ref_ds is not None:
        assert got_ds is not None and torch.equal(got_ds, ref_ds)


def test_fused_scatter_multimodal_two_disjoint_modalities_and_mixed_dtype() -> None:
    device = _npu_device()
    torch.manual_seed(23)
    num_tokens, visual_dim, num_level = 256, 2048, 3
    perm = torch.randperm(num_tokens, device=device)
    img_mask = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    vid_mask = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    img_mask[perm[:40]] = True
    vid_mask[perm[40:75]] = True
    img_emb = torch.randn((40, visual_dim * (1 + num_level)), dtype=torch.float32, device=device)
    vid_emb = torch.randn((35, visual_dim * (1 + num_level)), dtype=torch.bfloat16, device=device)

    ref_in = torch.randn((num_tokens, visual_dim), dtype=torch.bfloat16, device=device)
    got_in = ref_in.clone()
    ref_ds = torch.zeros((num_tokens, visual_dim * num_level), dtype=torch.bfloat16, device=device)
    got_ds = ref_ds.clone()

    _ref_scatter(ref_in, ref_ds, img_emb, img_mask, visual_dim, num_level)
    _ref_scatter(ref_in, ref_ds, vid_emb, vid_mask, visual_dim, num_level)
    assert fused_scatter_multimodal(got_in, got_ds, img_emb, img_mask, visual_dim, num_level)
    assert fused_scatter_multimodal(got_in, got_ds, vid_emb, vid_mask, visual_dim, num_level)
    assert torch.equal(got_in, ref_in)
    assert torch.equal(got_ds, ref_ds)


def test_fused_scatter_multimodal_empty_and_cpu_fallback() -> None:
    device = _npu_device()
    empty_in = torch.empty((0, 2048), dtype=torch.bfloat16, device=device)
    empty_ds = torch.empty((0, 6144), dtype=torch.bfloat16, device=device)
    empty_emb = torch.empty((0, 8192), dtype=torch.bfloat16, device=device)
    empty_mask = torch.empty((0,), dtype=torch.bool, device=device)
    assert fused_scatter_multimodal(empty_in, empty_ds, empty_emb, empty_mask, 2048, 3)

    cpu_in = torch.zeros((4, 16), dtype=torch.bfloat16)
    cpu_emb = torch.ones((2, 16), dtype=torch.bfloat16)
    cpu_mask = torch.tensor([True, False, True, False])
    assert not fused_scatter_multimodal(cpu_in, None, cpu_emb, cpu_mask, 16, 0)
