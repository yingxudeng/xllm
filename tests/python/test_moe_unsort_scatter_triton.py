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
    path = Path(__file__).resolve().parents[2] / "xllm/python/kernels_npu/triton/moe_unsort_scatter.py"
    spec = importlib.util.spec_from_file_location("moe_unsort_scatter_standalone", path)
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


def test_triton_moe_unsort_scatter_cpu_fallback() -> None:
    mod = _load_triton_module()
    eo = torch.randn((256, 6144), dtype=torch.bfloat16)
    order = torch.randperm(256, dtype=torch.int64)
    assert mod.triton_moe_unsort_scatter(eo, order) is None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_triton_moe_unsort_scatter_npu_bit_exact_and_graph() -> None:
    mod = _load_triton_module()
    device = torch.device("npu")

    # Small tensor (<1.5 MiB) in eager mode must return None.
    small = torch.randn((64, 6144), dtype=torch.bfloat16, device=device)
    small_order = torch.randperm(64, dtype=torch.int64, device=device)
    assert mod.triton_moe_unsort_scatter(small, small_order) is None

    # Bit-exact verification across GLM-5.3 (H=6144), DeepSeek-V3.2/V4 (H=7168), and FP16/BF16/int32/int64.
    torch.manual_seed(23)
    for num_rows, hidden, dtype, idx_dtype in (
        (128, 6144, torch.bfloat16, torch.int64),
        (257, 7168, torch.bfloat16, torch.int32),
        (512, 6144, torch.float16, torch.int64),
        (1024, 7168, torch.bfloat16, torch.int64),
    ):
        eo = torch.randn((num_rows, hidden), dtype=dtype, device=device)
        order = torch.randperm(num_rows, device=device).to(idx_dtype).contiguous()
        ref = torch.empty_like(eo)
        ref.index_copy_(0, order.to(torch.int64), eo)
        out = mod.triton_moe_unsort_scatter(eo, order)
        assert out is not None and out.is_contiguous()
        assert torch.equal(out, ref)

    # Real NPUGraph capture/replay (activates even for small <1.5 MiB tensors under capture).
    g_eo = torch.randn((32, 6144), dtype=torch.bfloat16, device=device)
    g_order = torch.randperm(32, dtype=torch.int64, device=device)
    g_ref = torch.empty_like(g_eo)
    g_ref.index_copy_(0, g_order, g_eo)
    # Warmup compile outside graph.
    _ = mod.triton_moe_unsort_scatter(
        torch.randn((128, 6144), dtype=torch.bfloat16, device=device),
        torch.randperm(128, dtype=torch.int64, device=device),
    )
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        g_out = mod.triton_moe_unsort_scatter(g_eo, g_order)
    assert g_out is not None
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(g_out, g_ref)
    del g
