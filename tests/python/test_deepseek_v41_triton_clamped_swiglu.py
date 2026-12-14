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

import importlib.util

import pytest
import torch
import torch.nn.functional as F

from xllm.python.models import deepseek_v41 as ds41


def _has_npu_triton() -> bool:
    if importlib.util.find_spec("triton") is None:
        return False
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _ref_clamped_swiglu(g: torch.Tensor, u: torch.Tensor, limit: float, out_dtype: torch.dtype) -> torch.Tensor:
    gf, uf = g.float(), u.float()
    if 0.0 < limit < 1_000_000.0:
        uf = torch.clamp(uf, min=-limit, max=limit)
        gf = torch.clamp(gf, max=limit)
    return (F.silu(gf) * uf).to(out_dtype)


def test_clamped_swiglu_cpu_fallback() -> None:
    torch.manual_seed(0)
    x = torch.empty(4, 64, dtype=torch.bfloat16)
    g = torch.randn(4, 64, dtype=torch.bfloat16) * 5.0
    u = torch.randn(4, 64, dtype=torch.bfloat16) * 5.0
    out = ds41._swiglu_clamped(x, g, u, lambda t: t, limit=7.0)
    assert torch.equal(out, _ref_clamped_swiglu(g, u, 7.0, torch.bfloat16))


@pytest.mark.skipif(not _has_npu_triton(), reason="Ascend NPU + Triton required")
def test_npu_triton_clamped_swiglu_bit_exact() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(42)

    for dtype in (torch.bfloat16, torch.float16):
        for limit in (0.0, 7.0):
            for num_tokens in (1, 17, 256):
                x = torch.empty(num_tokens, 2048, dtype=dtype, device=device)
                g = torch.randn(num_tokens, 2048, dtype=dtype, device=device) * 4.0
                u = torch.randn(num_tokens, 2048, dtype=dtype, device=device) * 4.0
                ref = _ref_clamped_swiglu(g, u, limit, dtype)
                opt = ds41._swiglu_clamped(x, g, u, lambda t: t, limit=limit)
                assert torch.equal(opt, ref), f"mismatch dtype={dtype} limit={limit} T={num_tokens}"

    # Empty batch falls back cleanly.
    empty_x = torch.empty((0, 2048), dtype=torch.bfloat16, device=device)
    assert ds41._swiglu_clamped(empty_x, empty_x, empty_x, lambda t: t, limit=7.0).shape == (0, 2048)
