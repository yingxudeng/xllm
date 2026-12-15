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


def _load_kernel_module():
    spec = importlib.util.spec_from_file_location(
        "glm52_attn_dp_kv_rope_test",
        ROOT / "xllm/python/kernels_npu/triton/glm52_attn_dp_kv_rope.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["glm52_attn_dp_kv_rope_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_glm52_kv_norm_rope_returns_none_on_cpu_or_ineligible_shapes() -> None:
    mod = _load_kernel_module()
    kv = torch.randn(4, 576, dtype=torch.bfloat16)
    w = torch.ones(512, dtype=torch.bfloat16)
    cos = torch.ones(4, 64, dtype=torch.bfloat16)
    sin = torch.zeros(4, 64, dtype=torch.bfloat16)
    assert mod.triton_glm52_kv_norm_interleave_rope(kv, w, cos, sin, 512, 64, 1e-6) is None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_glm52_kv_norm_rope_matches_npu_reference_and_graph() -> None:
    import torch_npu

    mod = _load_kernel_module()
    device = torch.device("npu:0")
    eps = 1e-6

    for dtype in (torch.bfloat16, torch.float16):
        w = torch.randn(512, dtype=dtype, device=device)
        for num_tokens in (1, 8, 33, 256):
            kv_big = torch.randn(num_tokens + 4, 576, dtype=dtype, device=device)
            kv = kv_big[2 : 2 + num_tokens]
            angles = torch.randn(num_tokens + 4, 32, dtype=torch.float32, device=device)
            cos_big = torch.cat([angles.cos(), angles.cos()], dim=-1).to(dtype)
            sin_big = torch.cat([angles.sin(), angles.sin()], dim=-1).to(dtype)
            cos = cos_big[2 : 2 + num_tokens]
            sin = sin_big[2 : 2 + num_tokens]

            k_lat_raw, k_rope = kv.split([512, 64], dim=-1)
            ref_lat = torch_npu.npu_rms_norm(k_lat_raw, w, epsilon=eps)[0].unsqueeze(1)
            ref_pe = torch_npu.npu_interleave_rope(
                k_rope.unsqueeze(1).unsqueeze(1).contiguous(),
                cos.unsqueeze(1).unsqueeze(1),
                sin.unsqueeze(1).unsqueeze(1),
            ).squeeze(1)

            res = mod.triton_glm52_kv_norm_interleave_rope(kv, w, cos, sin, 512, 64, eps)
            assert res is not None
            got_lat, got_pe = res
            assert got_lat.shape == ref_lat.shape and got_pe.shape == ref_pe.shape
            assert torch.cosine_similarity(got_lat.float().reshape(-1), ref_lat.float().reshape(-1), dim=0) > 0.99999
            assert (got_pe.float() - ref_pe.float()).abs().max().item() <= (1e-2 if dtype == torch.bfloat16 else 2e-3)

    kv = torch.randn(32, 576, dtype=torch.bfloat16, device=device)
    w = torch.randn(512, dtype=torch.bfloat16, device=device)
    angles = torch.randn(32, 32, dtype=torch.float32, device=device)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).to(torch.bfloat16)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).to(torch.bfloat16)
    ref_out = mod.triton_glm52_kv_norm_interleave_rope(kv, w, cos, sin, 512, 64, eps)
    assert ref_out is not None
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        g_out = mod.triton_glm52_kv_norm_interleave_rope(kv, w, cos, sin, 512, 64, eps)
    assert g_out is not None
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(g_out[0], ref_out[0])
    assert torch.equal(g_out[1], ref_out[1])
    del g
    torch.npu.empty_cache()
