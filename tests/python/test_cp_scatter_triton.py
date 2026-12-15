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
    path = Path(__file__).resolve().parents[2] / "xllm/python/kernels_npu/triton/cp_scatter.py"
    spec = importlib.util.spec_from_file_location("cp_scatter_standalone", path)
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


def test_triton_cp_scatter_rows_cpu_and_guard_fallback() -> None:
    mod = _load_triton_module()
    src = torch.randn((8, 64), dtype=torch.bfloat16)
    idx = torch.arange(8, dtype=torch.int64)
    # CPU tensor must cleanly fall back to None.
    assert mod.triton_cp_scatter_rows(src, idx, 8) is None
    # Non-zero fill on BF16 must fall back cleanly.
    assert mod.triton_cp_scatter_rows(src, idx, 10, torch.ones(10, dtype=torch.bool), fill_value=-1) is None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_triton_cp_scatter_rows_npu_bit_exact_and_graph() -> None:
    mod = _load_triton_module()
    device = torch.device("npu")

    # Small tensor (<2 MiB) in eager mode must return None to avoid launch regression.
    small_src = torch.randn((32, 16, 512), dtype=torch.bfloat16, device=device)
    small_idx = torch.arange(32, dtype=torch.int64, device=device)
    assert mod.triton_cp_scatter_rows(small_src, small_idx, 32) is None

    # Non-zero fill on BF16 with padding must return None.
    big_bf16 = torch.randn((256, 16, 512), dtype=torch.bfloat16, device=device)
    big_idx = torch.arange(256, dtype=torch.int64, device=device)
    big_mask = torch.zeros(264, dtype=torch.bool, device=device)
    big_mask[:256] = True
    assert mod.triton_cp_scatter_rows(big_bf16, big_idx, 264, big_mask, fill_value=-1) is None

    # Exact bit-identical verification across MLA BF16, GQA BF16, and Indexer INT32 (fill=-1).
    torch.manual_seed(7)
    cases = [
        # (total_local, pad_rows, tail_shape, dtype, idx_dtype, fill_value)
        (256, 0, (16, 512), torch.bfloat16, torch.int64, 0),
        (512, 37, (16, 512), torch.bfloat16, torch.int32, 0),
        (512, 19, (4096,), torch.bfloat16, torch.int64, 0),
        (512, 0, (4096,), torch.float16, torch.int64, 0),
        (512, 29, (1, 2048), torch.int32, torch.int64, -1),
        (512, 0, (1, 2048), torch.int32, torch.int32, -1),
    ]
    for total_local, pad_rows, tail_shape, dtype, idx_dtype, fill_value in cases:
        num_real = total_local - pad_rows
        if dtype == torch.int32:
            src = torch.randint(-100, 10000, (num_real, *tail_shape), dtype=dtype, device=device)
        else:
            src = torch.randn((num_real, *tail_shape), dtype=dtype, device=device)
        perm = torch.randperm(total_local, device=device)
        q_idx = perm[:num_real].sort().values.to(idx_dtype).contiguous()
        vmask = torch.zeros(total_local, dtype=torch.bool, device=device)
        vmask[q_idx.to(torch.int64)] = True

        ref = torch.full((total_local, *tail_shape), fill_value, dtype=dtype, device=device)
        ref.index_copy_(0, q_idx.to(torch.int64), src)

        out = mod.triton_cp_scatter_rows(
            src,
            q_idx,
            total_local,
            vmask if pad_rows > 0 else None,
            fill_value=fill_value,
        )
        assert out is not None
        assert out.shape == ref.shape and out.dtype == ref.dtype and out.is_contiguous()
        assert torch.equal(out, ref), f"mismatch on case {(total_local, pad_rows, tail_shape, dtype, fill_value)}"

    # Real NPUGraph capture/replay verification (even on small <2 MiB tensors inside graph).
    g_src = torch.randn((16, 16, 512), dtype=torch.bfloat16, device=device)
    g_idx = torch.arange(0, 32, 2, dtype=torch.int64, device=device)
    g_mask = torch.zeros(32, dtype=torch.bool, device=device)
    g_mask[g_idx] = True
    g_ref = torch.zeros((32, 16, 512), dtype=torch.bfloat16, device=device)
    g_ref.index_copy_(0, g_idx, g_src)
    # Warmup compile outside graph with >=2 MiB tensor.
    _ = mod.triton_cp_scatter_rows(big_bf16, big_idx, 264, big_mask, fill_value=0)
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        g_out = mod.triton_cp_scatter_rows(g_src, g_idx, 32, g_mask, fill_value=0)
    g.replay()
    torch.npu.synchronize()
    assert g_out is not None and torch.equal(g_out, g_ref)
    del g
