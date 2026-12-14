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


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _check_folded_scale(device: torch.device) -> None:
    torch.manual_seed(0)
    n_heads = 32
    softmax_scale = 128**-0.5
    slab = torch.randn(4, 16, n_heads, 256, dtype=torch.float32, device=device)
    weights = torch.randn(4, 16, n_heads, dtype=torch.bfloat16, device=device)

    ref_w = weights.float().mul_(n_heads**-0.5)
    ref_slab = torch.relu(slab) * softmax_scale
    ref = torch.einsum("bshp,bsh->bsp", ref_slab, ref_w)

    opt_w = weights.float().mul_((n_heads**-0.5) * softmax_scale)
    opt_slab = torch.relu(slab)
    opt = torch.einsum("bshp,bsh->bsp", opt_slab, opt_w)

    assert (ref - opt).abs().max().item() <= 1e-5


def test_folded_softmax_scale_cpu() -> None:
    _check_folded_scale(torch.device("cpu"))


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_folded_softmax_scale_npu() -> None:
    _check_folded_scale(torch.device("npu:0"))
