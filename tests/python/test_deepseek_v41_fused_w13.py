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
import torch.nn as nn

from xllm.python.models.deepseek_v41 import _project_gate_up, _swiglu_clamped


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _make_owner(device: torch.device, hidden: int, inter: int) -> nn.Module:
    m = nn.Module()
    m.w1 = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16, device=device)
    m.w3 = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16, device=device)
    m.w2 = nn.Linear(inter, hidden, bias=False, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        nn.init.normal_(m.w1.weight, std=0.02)
        nn.init.normal_(m.w3.weight, std=0.02)
        nn.init.normal_(m.w2.weight, std=0.02)
    return m


def test_cpu_fallback_parity() -> None:
    torch.manual_seed(0)
    m = _make_owner(torch.device("cpu"), 64, 32)
    x = torch.randn(8, 64, dtype=torch.bfloat16)
    g, u = _project_gate_up(m, m.w1, m.w3, x)
    assert getattr(m, "_fused_w13_cache", None) is None
    assert torch.equal(g, m.w1(x))
    assert torch.equal(u, m.w3(x))


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_npu_fused_w13_parity_and_mutation_invalidation() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(42)
    m = _make_owner(device, 5120, 1536)
    x = torch.randn(32, 5120, dtype=torch.bfloat16, device=device)

    ref = _swiglu_clamped(x, m.w1(x), m.w3(x), m.w2, limit=7.0)
    g, u = _project_gate_up(m, m.w1, m.w3, x)
    assert getattr(m, "_fused_w13_cache", None) is not None
    opt = _swiglu_clamped(x, g, u, m.w2, limit=7.0)
    cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), opt.float().flatten(), dim=0).item()
    assert cos >= 0.99998

    # Mutating w1 in place invalidates the fused cache.
    with torch.no_grad():
        m.w1.weight.mul_(2.0)
    ref2 = _swiglu_clamped(x, m.w1(x), m.w3(x), m.w2, limit=7.0)
    g2, u2 = _project_gate_up(m, m.w1, m.w3, x)
    opt2 = _swiglu_clamped(x, g2, u2, m.w2, limit=7.0)
    cos2 = torch.nn.functional.cosine_similarity(ref2.float().flatten(), opt2.float().flatten(), dim=0).item()
    assert cos2 >= 0.99998
