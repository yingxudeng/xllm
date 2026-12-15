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
    path = Path(__file__).resolve().parents[2] / "xllm/python/kernels_npu/triton/kda_state_scatter.py"
    spec = importlib.util.spec_from_file_location("kda_state_scatter_standalone", path)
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


def test_triton_kda_scatter_states_cpu_fallback() -> None:
    mod = _load_triton_module()
    cc = torch.zeros((8, 3, 64), dtype=torch.bfloat16)
    sc = torch.zeros((8, 4, 16, 16), dtype=torch.float32)
    cs = torch.randn((2, 3, 64), dtype=torch.bfloat16)
    fs = torch.randn((2, 4, 16, 16), dtype=torch.float32)
    idx = torch.tensor([1, 5], dtype=torch.int64)
    assert mod.triton_kda_scatter_states(cc, idx, cs, sc, idx, fs) is False


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_triton_kda_scatter_states_npu_bit_exact_and_graph() -> None:
    mod = _load_triton_module()
    device = torch.device("npu")

    # B<4 eager (B=1, B=2) must fall back (returns False) to avoid launch overhead regression.
    cc1 = torch.zeros((16, 3, 6144), dtype=torch.bfloat16, device=device)
    sc1 = torch.zeros((16, 16, 128, 128), dtype=torch.float32, device=device)
    cs1 = torch.randn((1, 3, 6144), dtype=torch.bfloat16, device=device)
    fs1 = torch.randn((1, 16, 128, 128), dtype=torch.float32, device=device)
    idx1 = torch.tensor([3], dtype=torch.int64, device=device)
    assert mod.triton_kda_scatter_states(cc1, idx1, cs1, sc1, idx1, fs1) is False
    assert (
        mod.triton_kda_scatter_states(
            cc1,
            torch.tensor([3, 7], dtype=torch.int64, device=device),
            cs1.repeat(2, 1, 1),
            sc1,
            torch.tensor([3, 7], dtype=torch.int64, device=device),
            fs1.repeat(2, 1, 1, 1),
        )
        is False
    )

    # Verify bit-exact writeback across FP32 & BF16 final_state, int32 & int64 indices, and B=2/4/16/32.
    torch.manual_seed(11)
    for batch_size, final_dtype, idx_dtype in (
        (4, torch.float32, torch.int64),
        (4, torch.bfloat16, torch.int32),
        (16, torch.float32, torch.int64),
        (32, torch.float16, torch.int64),
    ):
        slots = 64
        conv_cache_ref = torch.randn((slots, 3, 6144), dtype=torch.bfloat16, device=device)
        ssm_cache_ref = torch.randn((slots, 16, 128, 128), dtype=torch.float32, device=device)
        conv_cache_tri = conv_cache_ref.clone()
        ssm_cache_tri = ssm_cache_ref.clone()

        conv_state = torch.randn((batch_size, 3, 6144), dtype=torch.bfloat16, device=device)
        final_state = torch.randn((batch_size, 16, 128, 128), dtype=final_dtype, device=device)
        conv_idx = torch.randperm(slots, device=device)[:batch_size].to(idx_dtype).contiguous()
        ssm_idx = torch.randperm(slots, device=device)[:batch_size].to(idx_dtype).contiguous()

        conv_cache_ref.index_copy_(0, conv_idx.to(torch.int64), conv_state)
        ssm_cache_ref.index_copy_(0, ssm_idx.to(torch.int64), final_state.float().contiguous())

        ok = mod.triton_kda_scatter_states(conv_cache_tri, conv_idx, conv_state, ssm_cache_tri, ssm_idx, final_state)
        assert ok is True
        assert torch.equal(conv_cache_tri, conv_cache_ref)
        assert torch.equal(ssm_cache_tri, ssm_cache_ref)

    # Real NPUGraph capture/replay verification (even at B=1, graph enables Triton!).
    cc_ref = torch.randn((16, 3, 6144), dtype=torch.bfloat16, device=device)
    sc_ref = torch.randn((16, 16, 128, 128), dtype=torch.float32, device=device)
    cc_g = cc_ref.clone()
    sc_g = sc_ref.clone()
    cc_ref.index_copy_(0, idx1, cs1)
    sc_ref.index_copy_(0, idx1, fs1)

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        handled = mod.triton_kda_scatter_states(cc_g, idx1, cs1, sc_g, idx1, fs1)
    assert handled is True
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(cc_g, cc_ref)
    assert torch.equal(sc_g, sc_ref)
    del g
