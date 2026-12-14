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

"""Unit tests for fused Ascend Triton KDA Conv+SSM masked state gather."""

from __future__ import annotations

import pytest
import torch


def test_triton_kda_state_gather_cpu_returns_none() -> None:
    try:
        from xllm.python.kernels_npu.triton.kda_state_gather import triton_kda_masked_state_gather
    except ImportError:
        pytest.skip("triton not available")

    conv = torch.randn(4, 3, 64, dtype=torch.bfloat16)
    ssm = torch.randn(4, 2, 16, 16, dtype=torch.float32)
    idx = torch.tensor([0, 2], dtype=torch.int64)
    his = torch.tensor([0, 1], dtype=torch.int64)
    assert triton_kda_masked_state_gather(conv, idx, ssm, idx, his) is None


def test_triton_kda_state_gather_npu_bit_exact_and_graph() -> None:
    try:
        import torch_npu  # noqa: F401

        from xllm.python.kernels_npu.triton.kda_state_gather import triton_kda_masked_state_gather
    except ImportError:
        pytest.skip("torch_npu or triton not available")
    if not torch.npu.is_available():
        pytest.skip("NPU not available")

    device = torch.device("npu:0")
    conv_cache = torch.randn((64, 3, 6144), dtype=torch.bfloat16, device=device)
    ssm_cache = torch.randn((64, 16, 128, 128), dtype=torch.float32, device=device)
    # Poison slot 0 with NaN/Inf to verify raw-bit cold zeroing never leaks NaN.
    conv_cache[0, 0, 0] = float("nan")
    ssm_cache[0, 0, 0, 0] = float("nan")
    ssm_cache[0, 1, 0, 0] = float("inf")

    # 1. Eager >=32 MB (B=32, ~34 MB): activates directly, 100% bit-exact.
    batch = 32
    c_idx = torch.randint(1, 64, (batch,), dtype=torch.int64, device=device)
    s_idx = torch.randint(1, 64, (batch,), dtype=torch.int32, device=device)
    c_idx[0] = 0
    s_idx[0] = 0
    for his_dtype in (torch.int64, torch.bool, torch.int32):
        his = torch.tensor([0 if i % 2 == 0 else 1 for i in range(batch)], dtype=his_dtype, device=device)
        got = triton_kda_masked_state_gather(conv_cache, c_idx, ssm_cache, s_idx, his)
        assert got is not None
        ref_c = conv_cache.index_select(0, c_idx)
        ref_s = ssm_cache.index_select(0, s_idx.to(torch.int64))
        cold = ~his.to(torch.bool)
        ref_c.masked_fill_(cold.view(batch, 1, 1), 0)
        ref_s.masked_fill_(cold.view(batch, 1, 1, 1), 0)
        assert torch.equal(got[0], ref_c)
        assert torch.equal(got[1], ref_s)

    # 2. Small Eager (<32 MB) returns None to avoid host dispatch overhead.
    small_idx = torch.tensor([0, 3], dtype=torch.int64, device=device)
    small_his = torch.tensor([0, 1], dtype=torch.int64, device=device)
    assert triton_kda_masked_state_gather(conv_cache, small_idx, ssm_cache, small_idx, small_his) is None

    # 3. Small batch activates under real NPUGraph capture & replay (dynamic refresh).
    g_c_idx = torch.tensor([0, 5, 11, 20], dtype=torch.int64, device=device)
    g_s_idx = torch.tensor([0, 7, 13, 21], dtype=torch.int64, device=device)
    g_his = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=device)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        g_res = triton_kda_masked_state_gather(conv_cache, g_c_idx, ssm_cache, g_s_idx, g_his)
    assert g_res is not None
    torch.npu.synchronize()
    g_c_idx.copy_(torch.tensor([2, 0, 9, 15], dtype=torch.int64, device=device))
    g_s_idx.copy_(torch.tensor([3, 0, 10, 16], dtype=torch.int64, device=device))
    g_his.copy_(torch.tensor([1, 0, 1, 0], dtype=torch.int64, device=device))
    g.replay()
    torch.npu.synchronize()
    ref_gc = conv_cache.index_select(0, g_c_idx)
    ref_gs = ssm_cache.index_select(0, g_s_idx)
    cold_g = ~g_his.to(torch.bool)
    ref_gc.masked_fill_(cold_g.view(4, 1, 1), 0)
    ref_gs.masked_fill_(cold_g.view(4, 1, 1, 1), 0)
    assert torch.equal(g_res[0], ref_gc)
    assert torch.equal(g_res[1], ref_gs)
    del g
