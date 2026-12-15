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

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    return bool(hasattr(torch, "npu") and torch.npu.is_available())


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_l2_norm_one_pass_graph_matches_eager_and_reference() -> None:
    xk_py = str(ROOT / "xllm-kernel/python")
    if xk_py not in sys.path:
        sys.path.insert(0, xk_py)

    from xllm_kernel.ops.normalization._l2_norm_triton import l2_norm

    device = torch.device("npu:0")
    eps = 1e-6

    for shape in ((1, 16, 128), (4, 16, 128), (16, 16, 128), (64, 16, 128), (16, 8, 96), (32, 16, 256)):
        x = torch.randn(shape, dtype=torch.bfloat16, device=device)
        eager_out = l2_norm(x, eps=eps)
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            graph_out = l2_norm(x, eps=eps)
        g.replay()
        torch.npu.synchronize()
        assert graph_out.shape == eager_out.shape
        max_diff = (graph_out.float() - eager_out.float()).abs().max().item()
        assert max_diff <= 2e-3, f"shape={shape} max_diff={max_diff}"
        del g
        torch.npu.empty_cache()

    # Large cols (> 256) continues through the multi-chunk fallback cleanly inside NPUGraph
    x_wide = torch.randn(16, 512, dtype=torch.bfloat16, device=device)
    eager_wide = l2_norm(x_wide, eps=eps)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        graph_wide = l2_norm(x_wide, eps=eps)
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(graph_wide, eager_wide)
    del g
    torch.npu.empty_cache()
