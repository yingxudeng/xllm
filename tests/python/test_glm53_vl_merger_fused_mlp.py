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
"""Parity tests for GLM-5.3-VL VisionPatchMerger fused gate_up GEMM and clamped SwiGLU."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.models.glm5_next_vl import VisionPatchMerger


def _ref_merger(merger: VisionPatchMerger, x: torch.Tensor) -> torch.Tensor:
    h = merger.act1(merger.post_projection_norm(merger.proj(x)))
    g = merger.gate_proj(h).clamp(min=None, max=merger.swiglu_limit)
    u = merger.up_proj(h).clamp(min=-merger.swiglu_limit, max=merger.swiglu_limit)
    return merger.down_proj(merger.act_fn(g) * u)


def test_vision_patch_merger_cpu_parity() -> None:
    torch.manual_seed(0)
    m = VisionPatchMerger(dim=32, context_dim=64, hidden_act="silu", bias=False, tp_size=1, swiglu_limit=10.0)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(std=0.05)
    x = torch.randn(8, 32)
    assert torch.equal(m(x), _ref_merger(m, x))


def test_vision_patch_merger_npu_fused_and_storage_aliasing() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    for act in ("silu", "gelu"):
        for bias in (False, True):
            m = VisionPatchMerger(
                dim=128,
                context_dim=4096,
                hidden_act=act,
                bias=bias,
                tp_size=1,
                swiglu_limit=10.0,
            ).to(device="npu", dtype=torch.bfloat16)
            with torch.no_grad():
                for p in m.parameters():
                    p.normal_(std=0.05)
            # N=512 * 4096 = 2.1M >= 1.5M triggers fused path on silu; N=64 stays gated
            for n_tok in (64, 512):
                x = torch.randn(n_tok, 128, device="npu", dtype=torch.bfloat16)
                ref = _ref_merger(m, x)
                out = m(x)
                cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
                assert cos > 0.9999, f"act={act} bias={bias} N={n_tok} cos={cos}"
            if act == "silu":
                w_gu, _ = m._get_fused_gate_up()
                assert m.gate_proj.weight.untyped_storage().data_ptr() == w_gu.untyped_storage().data_ptr()
                assert m.up_proj.weight.untyped_storage().data_ptr() == w_gu.untyped_storage().data_ptr()
                # Verify in-place reload invalidates cache cleanly.
                with torch.no_grad():
                    m.gate_proj.weight.normal_(std=0.05)
                x = torch.randn(512, 128, device="npu", dtype=torch.bfloat16)
                ref2 = _ref_merger(m, x)
                out2 = m(x)
                assert F.cosine_similarity(out2.float().flatten(), ref2.float().flatten(), dim=0).item() > 0.9999
