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
from pathlib import Path

import pytest
import torch


def _load_triton_module():
    path = Path(__file__).resolve().parents[2] / "xllm/python/kernels_npu/triton/gdn_verify_pad.py"
    spec = importlib.util.spec_from_file_location("gdn_verify_pad_standalone", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _ref_pad4(qkv, a, b, z, d2p, batch_size: int, width: int):
    res = []
    for t in (qkv, a, b, z):
        t2 = torch.cat((t, torch.zeros_like(t[:1])), dim=0).index_select(0, d2p.to(torch.int64))
        res.append(t2.reshape(batch_size, width, *t.shape[1:]))
    return tuple(res)


def test_triton_gdn_verify_pad4_cpu_fallback() -> None:
    mod = _load_triton_module()
    qkv = torch.randn((3, 64), dtype=torch.bfloat16)
    a = torch.randn((3, 8), dtype=torch.bfloat16)
    b = torch.randn((3, 8), dtype=torch.bfloat16)
    z = torch.randn((3, 32), dtype=torch.bfloat16)
    d2p = torch.tensor([0, 1, 3, 2], dtype=torch.int64)
    assert mod.triton_gdn_verify_pad4(qkv, a, b, z, d2p, 2, 2) is None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_triton_gdn_verify_pad4_npu_bit_exact_and_graph() -> None:
    mod = _load_triton_module()
    device = torch.device("npu")

    torch.manual_seed(37)
    for batch_size, width, qkv_d, z_d, ab_d, dtype, idx_dtype in (
        (1, 4, 2560, 1024, 8, torch.bfloat16, torch.int64),
        (4, 4, 2560, 1024, 8, torch.bfloat16, torch.int32),
        (16, 4, 5120, 2048, 16, torch.bfloat16, torch.int64),
        (16, 8, 2560, 1024, 12, torch.float16, torch.int64),
        (32, 4, 2560, 1024, 8, torch.bfloat16, torch.int64),
    ):
        total_dense = batch_size * width
        num_packed = max(1, (total_dense * 3) // 4)
        qkv = torch.randn((num_packed, qkv_d), dtype=dtype, device=device)
        z = torch.randn((num_packed, z_d), dtype=dtype, device=device)
        a = torch.randn((num_packed, ab_d), dtype=dtype, device=device)
        b = torch.randn((num_packed, ab_d), dtype=dtype, device=device)
        d2p = torch.full((total_dense,), num_packed, dtype=idx_dtype, device=device)
        chosen = torch.randperm(total_dense, device=device)[:num_packed].sort().values
        d2p[chosen] = torch.arange(num_packed, dtype=idx_dtype, device=device)

        ref = _ref_pad4(qkv, a, b, z, d2p, batch_size, width)
        out = mod.triton_gdn_verify_pad4(qkv, a, b, z, d2p, batch_size, width)
        assert out is not None
        for tri_t, ref_t in zip(out, ref):
            assert tri_t.shape == ref_t.shape and tri_t.is_contiguous()
            assert torch.equal(tri_t, ref_t)

    # Real NPUGraph capture/replay verification.
    b_g, w_g = 16, 4
    total_g = b_g * w_g
    np_g = 50
    qkv_g = torch.randn((np_g, 2560), dtype=torch.bfloat16, device=device)
    z_g = torch.randn((np_g, 1024), dtype=torch.bfloat16, device=device)
    a_g = torch.randn((np_g, 8), dtype=torch.bfloat16, device=device)
    b_t = torch.randn((np_g, 8), dtype=torch.bfloat16, device=device)
    d2p_g = torch.full((total_g,), np_g, dtype=torch.int64, device=device)
    d2p_g[:np_g] = torch.arange(np_g, dtype=torch.int64, device=device)
    ref_g = _ref_pad4(qkv_g, a_g, b_t, z_g, d2p_g, b_g, w_g)

    _ = mod.triton_gdn_verify_pad4(qkv_g, a_g, b_t, z_g, d2p_g, b_g, w_g)
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out_g = mod.triton_gdn_verify_pad4(qkv_g, a_g, b_t, z_g, d2p_g, b_g, w_g)
    assert out_g is not None
    g.replay()
    torch.npu.synchronize()
    for tri_t, ref_t in zip(out_g, ref_g):
        assert torch.equal(tri_t, ref_t)
    del g
