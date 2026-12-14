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
"""Bit-exact parity tests for cached-plan & Triton DeepSeek-V4 CSA prefill PA_ND KV packer."""

from __future__ import annotations

import pytest
import torch

from xllm.python.attention.csa_attention import _build_prefill_pa_nd_kv


def _ref_build_prefill_pa_nd_kv(
    kv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    block_table_hint: torch.Tensor | None,
    block_size: int,
    cu_seqlens_dst: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cu_seqlens.numel() <= 1:
        return torch.empty(0), torch.empty(0)
    batch_size = cu_seqlens.numel() - 1
    cu = cu_seqlens.to(torch.device("cpu")).to(torch.int64).tolist()
    dst_cu = (
        cu_seqlens_dst.to(torch.device("cpu")).to(torch.int64).tolist()
        if cu_seqlens_dst is not None and cu_seqlens_dst.numel() == batch_size + 1
        else None
    )
    dst_lens = []
    total_blocks = 0
    max_blocks_per_req = 0
    for i in range(batch_size):
        q_len = dst_cu[i + 1] - dst_cu[i] if dst_cu is not None else cu[i + 1] - cu[i]
        dst_lens.append(q_len)
        blocks = (q_len + block_size - 1) // block_size
        total_blocks += blocks
        max_blocks_per_req = max(max_blocks_per_req, blocks)
    if total_blocks <= 0:
        return torch.empty(0), torch.empty(0)
    table_cols = max(
        block_table_hint.size(1) if block_table_hint is not None and block_table_hint.dim() > 1 else 0,
        max_blocks_per_req,
    )
    packed_kv = torch.zeros(total_blocks + 1, block_size, kv.size(1), kv.size(2), dtype=kv.dtype, device=kv.device)
    table_data = [0] * (batch_size * table_cols)
    next_block = 1
    for req in range(batch_size):
        q_start = cu[req]
        q_len = dst_lens[req]
        blocks = (q_len + block_size - 1) // block_size
        if q_len <= 0:
            continue
        for j in range(blocks):
            table_data[req * table_cols + j] = next_block + j
        copy_len = min(q_len, cu[req + 1] - q_start)
        if copy_len > 0:
            target = packed_kv[next_block : next_block + blocks].view(blocks * block_size, kv.size(1), kv.size(2))
            target[q_len - copy_len : q_len].copy_(kv[q_start : q_start + copy_len])
        next_block += blocks
    table = torch.tensor(table_data, dtype=torch.int32, device=kv.device).view(batch_size, table_cols)
    return packed_kv, table


def test_prefill_pa_nd_kv_cpu_and_cache_reuse() -> None:
    torch.manual_seed(0)
    cu = torch.tensor([0, 7, 7, 20], dtype=torch.int32)
    dst_cu = torch.tensor([0, 10, 10, 25], dtype=torch.int32)
    kv = torch.randn(20, 1, 64, dtype=torch.float32)
    hint = torch.zeros(3, 4, dtype=torch.int32)
    cache: dict = {}

    p0, t0 = _ref_build_prefill_pa_nd_kv(kv, cu, hint, 8, dst_cu)
    p1, t1 = _build_prefill_pa_nd_kv(kv, cu, hint, 8, dst_cu, plan_cache=cache)
    p2, t2 = _build_prefill_pa_nd_kv(kv, cu, hint, 8, dst_cu, plan_cache=cache)
    assert torch.equal(p0, p1) and torch.equal(t0, t1)
    assert torch.equal(p0, p2) and t1 is t2
    assert len(cache) == 1


def test_prefill_pa_nd_kv_npu_bit_exact_parity() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for lens, dst_lens in [
            ([257], None),
            ([128], None),
            ([130, 0, 255, 64], None),
            ([100, 150, 80], [140, 150, 128]),
        ]:
            cu_list = [0]
            for x in lens:
                cu_list.append(cu_list[-1] + x)
            cu = torch.tensor(cu_list, dtype=torch.int32, device="npu")
            dst_cu = None
            if dst_lens is not None:
                d_list = [0]
                for x in dst_lens:
                    d_list.append(d_list[-1] + x)
                dst_cu = torch.tensor(d_list, dtype=torch.int32, device="npu")
            kv = torch.randn(cu_list[-1], 1, 576, dtype=dtype, device="npu")
            hint = torch.zeros(len(lens), 8, dtype=torch.int32, device="npu")
            cache: dict = {}

            p_ref, t_ref = _ref_build_prefill_pa_nd_kv(kv, cu, hint, 128, dst_cu)
            p_opt1, t_opt1 = _build_prefill_pa_nd_kv(kv, cu, hint, 128, dst_cu, plan_cache=cache)
            p_opt2, t_opt2 = _build_prefill_pa_nd_kv(kv, cu, hint, 128, dst_cu, plan_cache=cache)
            assert p_opt1.dtype == p_ref.dtype and torch.equal(p_opt1, p_ref)
            assert torch.equal(t_opt1, t_ref)
            assert torch.equal(p_opt2, p_ref) and t_opt1 is t_opt2
