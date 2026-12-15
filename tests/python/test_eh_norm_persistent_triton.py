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


def _load_eh_norm_module():
    spec = importlib.util.spec_from_file_location(
        "eh_norm_persistent_test",
        ROOT / "xllm/python/kernels_npu/triton/eh_norm.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eh_norm_persistent_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def _ref_eh_norm(
    embed: torch.Tensor,
    carried: torch.Tensor,
    enorm_w: torch.Tensor,
    hnorm_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    e_f = embed.float()
    c_f = carried.float()
    e_out = (e_f * torch.rsqrt(e_f.pow(2).mean(dim=-1, keepdim=True) + eps) * enorm_w.float()).to(embed.dtype)
    c_out = (c_f * torch.rsqrt(c_f.pow(2).mean(dim=-1, keepdim=True) + eps) * hnorm_w.float()).to(carried.dtype)
    return torch.cat((e_out, c_out), dim=-1)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_fused_eh_norm_persistent_matches_reference_and_graph() -> None:
    mod = _load_eh_norm_module()
    device = torch.device("npu:0")
    eps = 1e-6

    for dtype in (torch.bfloat16, torch.float16):
        for hidden in (4096, 6144, 7168):
            ew = torch.randn(hidden, dtype=dtype, device=device)
            hw = torch.randn(hidden, dtype=dtype, device=device)
            for num_rows in (16, 64, 137, 256):
                e = torch.randn(num_rows, hidden, dtype=dtype, device=device)
                c = torch.randn(num_rows, hidden, dtype=dtype, device=device)
                got = mod.fused_eh_norm(e, c, ew, hw, eps)
                ref = _ref_eh_norm(e, c, ew, hw, eps)
                assert got.shape == (num_rows, 2 * hidden)
                tol = 2e-2 if dtype == torch.bfloat16 else 4e-3
                assert (got.float() - ref.float()).abs().max().item() <= tol

    # Verify NPUGraph capture & replay on the persistent branch (num_rows=128, H=7168)
    e = torch.randn(128, 7168, dtype=torch.bfloat16, device=device)
    c = torch.randn(128, 7168, dtype=torch.bfloat16, device=device)
    ew = torch.randn(7168, dtype=torch.bfloat16, device=device)
    hw = torch.randn(7168, dtype=torch.bfloat16, device=device)
    ref = mod.fused_eh_norm(e, c, ew, hw, eps)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        g_out = mod.fused_eh_norm(e, c, ew, hw, eps)
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(g_out, ref)
    del g
    torch.npu.empty_cache()
