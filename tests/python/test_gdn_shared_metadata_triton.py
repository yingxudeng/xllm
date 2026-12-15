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

"""Unit tests for Ascend Triton Qwen3.5 GDN shared metadata kernels."""

from __future__ import annotations

import pytest
import torch


def test_gdn_shared_metadata_triton_cpu_returns_none() -> None:
    try:
        from xllm.python.kernels_npu.triton.gdn_shared_metadata import (
            triton_gdn_shared_prefill_roles_slab,
            triton_gdn_shared_state_indices_mirrored,
        )
    except ImportError:
        pytest.skip("triton not available")

    rows = torch.arange(32, dtype=torch.int32).view(2, 16)
    idx = torch.tensor([-1, 0, 2], dtype=torch.int32)
    his = torch.tensor([False, True, True], dtype=torch.bool)
    assert triton_gdn_shared_prefill_roles_slab(rows, idx, idx, his, 1) is None
    assert (
        triton_gdn_shared_state_indices_mirrored(
            rows[:1], idx, 1, conv_stride=2, conv_numerator=1, conv_denominator=1, ssm_stride=4
        )
        is None
    )


def test_gdn_shared_metadata_triton_npu_bit_exact_and_graph() -> None:
    try:
        import torch_npu  # noqa: F401

        from xllm.python.kernels_npu.triton.gdn_shared_metadata import (
            triton_gdn_shared_prefill_roles_slab,
            triton_gdn_shared_state_indices_mirrored,
        )
    except ImportError:
        pytest.skip("torch_npu or triton not available")
    if not torch.npu.is_available():
        pytest.skip("NPU not available")

    device = torch.device("npu:0")
    groups = 48
    cap = 512
    # Test non-tight row stride (e.g., sliced capacity view) too.
    rows_slab_full = torch.randint(1, 8000, (2 * groups, cap + 16), dtype=torch.int32, device=device)
    rows_slab = rows_slab_full[:, :cap]

    for dtype in (torch.int32, torch.int64):
        for batch in (1, 17, 129):
            r_idx = torch.randint(-2, cap, (batch,), dtype=dtype, device=device)
            w_idx = torch.randint(-2, cap, (batch,), dtype=dtype, device=device)
            r_idx[0] = 0
            w_idx[0] = 0
            if batch > 1:
                r_idx[1] = -1
                w_idx[1] = -2
            his = torch.tensor([i % 2 == 0 for i in range(batch)], dtype=torch.bool, device=device)

            # PyTorch reference for _shared_prefill_indices
            cat_idx = torch.cat((r_idx, w_idx))
            sel = rows_slab.index_select(1, cat_idx.clamp_min(0).to(torch.int64))
            pad_t = torch.tensor(-1, dtype=dtype, device=device)
            packed = torch.where(cat_idx[None, :, None] > 0, sel.view(groups, 2, -1).transpose(1, 2).to(dtype), pad_t)
            packed_read = torch.where(his[None, :, None], packed[:, :batch], -1)
            scratch = rows_slab.view(groups, 2, cap)[:, :, 0].unsqueeze(1).to(dtype)
            lw = w_idx[None, :, None]
            nonpos_w = torch.where(lw == 0, scratch, lw)
            packed_write = torch.where(lw > 0, packed[:, batch:], nonpos_w)
            ref = torch.stack(
                (packed_read[:, :, 0], packed_write[:, :, 0], packed_read[:, :, 1], packed_write[:, :, 1])
            )

            got = triton_gdn_shared_prefill_roles_slab(rows_slab, r_idx, w_idx, his, groups)
            assert got is not None
            assert torch.equal(got, ref)

    # Mirrored mode: both integral conv_stride and ceiling division, plus out= and NPUGraph.
    rows_mir = torch.randint(1, 1024, (groups, cap), dtype=torch.int32, device=device)
    for conv_stride in (None, 3):
        idx = torch.tensor([-2, -1, 0, 1, 7, 19, 100, 255], dtype=torch.int32, device=device)
        sel = rows_mir.index_select(1, idx.clamp_min(0).to(torch.int64))
        if conv_stride is None:
            offs = sel.to(torch.int64) * 24
            conv = (torch.div(offs, 5, rounding_mode="floor") + torch.remainder(offs, 5).ne(0)).to(torch.int32)
        else:
            conv = sel * conv_stride
        ref_m = torch.where(
            idx[None, :, None] > 0,
            torch.stack((conv, sel * 6), dim=-1).to(torch.int32),
            torch.tensor(-1, dtype=torch.int32, device=device),
        )
        out_buf = torch.empty((groups, idx.numel(), 2), dtype=torch.int32, device=device)
        got_m = triton_gdn_shared_state_indices_mirrored(
            rows_mir,
            idx,
            groups,
            conv_stride=conv_stride,
            conv_numerator=24,
            conv_denominator=5,
            ssm_stride=6,
            out=out_buf,
        )
        assert got_m is not None and got_m.data_ptr() == out_buf.data_ptr()
        assert torch.equal(got_m, ref_m)

    # Real NPUGraph capture & replay with dynamic input refresh.
    g_idx = torch.tensor([-1, 0, 5, 11], dtype=torch.int32, device=device)
    g_out = torch.empty((groups, 4, 2), dtype=torch.int32, device=device)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        triton_gdn_shared_state_indices_mirrored(
            rows_mir, g_idx, groups, conv_stride=None, conv_numerator=24, conv_denominator=5, ssm_stride=6, out=g_out
        )
    torch.npu.synchronize()
    g_idx.copy_(torch.tensor([3, -1, 0, 27], dtype=torch.int32, device=device))
    g.replay()
    torch.npu.synchronize()
    sel_g = rows_mir.index_select(1, g_idx.clamp_min(0).to(torch.int64))
    offs_g = sel_g.to(torch.int64) * 24
    conv_g = (torch.div(offs_g, 5, rounding_mode="floor") + torch.remainder(offs_g, 5).ne(0)).to(torch.int32)
    ref_g = torch.where(
        g_idx[None, :, None] > 0,
        torch.stack((conv_g, sel_g * 6), dim=-1),
        torch.tensor(-1, dtype=torch.int32, device=device),
    )
    assert torch.equal(g_out, ref_g)
    del g
