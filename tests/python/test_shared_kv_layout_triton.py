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

"""Unit tests for Ascend Triton SharedKVCacheLayout index translation kernels."""

from __future__ import annotations

import pytest
import torch

from xllm.python.attention.backend import SharedKVCacheLayout


def _make_slab_layout(page_size: int = 128) -> SharedKVCacheLayout:
    return SharedKVCacheLayout(
        page_size_tokens=page_size,
        full_row_stride=1,
        conv_row_stride=1,
        ssm_row_stride=4,
        checkpoint_stride=4,
        num_slots=64,
        slot_bytes=96,
        num_linear_groups=2,
        conv_row_bytes=0,
        num_slabs=16,
        read_padding_page=99,
    )


def _make_mirrored_layout(
    *, conv_row_bytes: int = 20, slot_bytes: int = 96, full_row_stride: int = 4
) -> SharedKVCacheLayout:
    return SharedKVCacheLayout(
        page_size_tokens=128,
        full_row_stride=full_row_stride,
        conv_row_stride=None,
        ssm_row_stride=6,
        checkpoint_stride=4,
        num_slots=64,
        slot_bytes=slot_bytes,
        num_linear_groups=2,
        conv_row_bytes=conv_row_bytes,
        num_slabs=0,
        read_padding_page=6,
    )


def test_triton_shared_kv_layout_cpu_returns_none() -> None:
    try:
        from xllm.python.kernels_npu.triton.shared_kv_layout import (
            triton_full_block_table_strided,
            triton_full_slot_mapping,
            triton_linear_state_indices_mirrored,
            triton_linear_state_indices_slab,
        )
    except ImportError:
        pytest.skip("triton not available")

    x = torch.tensor([-1, 0, 5, 130], dtype=torch.int32)
    rows = torch.arange(32, dtype=torch.int32)
    assert triton_full_block_table_strided(x, 4) is None
    assert triton_full_slot_mapping(x, 128, rows=rows) is None
    assert triton_full_slot_mapping(x, 128, full_row_stride=4) is None
    assert triton_linear_state_indices_slab(x, rows) is None
    assert triton_linear_state_indices_mirrored(x, slots=rows, stride=3) is None


def test_shared_kv_layout_triton_npu_bit_exact_and_graph() -> None:
    try:
        import torch_npu  # noqa: F401

        from xllm.python.kernels_npu.triton import shared_kv_layout as mod
    except ImportError:
        pytest.skip("torch_npu or triton not available")
    if not torch.npu.is_available():
        pytest.skip("NPU not available")

    device = torch.device("npu:0")
    slab = _make_slab_layout()
    mirrored = _make_mirrored_layout()

    for dtype in (torch.int32, torch.int64):
        sm_cpu = torch.tensor([-1, 0, 1, 127, 128, 255, 513, -7], dtype=dtype)
        rows_1d_cpu = torch.randint(0, 1000, (64,), dtype=dtype)
        rows_2d_cpu = torch.randint(0, 1000, (4, 64), dtype=dtype)
        for rows_cpu in (rows_1d_cpu, rows_2d_cpu):
            ref = slab.full_slot_mapping(sm_cpu, rows_cpu)
            got = slab.full_slot_mapping(sm_cpu.to(device), rows_cpu.to(device))
            assert torch.equal(got.cpu(), ref)
            out_buf = torch.empty_like(got)
            got_out = slab.full_slot_mapping(sm_cpu.to(device), rows_cpu.to(device), out=out_buf)
            assert got_out.data_ptr() == out_buf.data_ptr()
            assert torch.equal(got_out.cpu(), ref)

        ref_sm_str = mirrored.full_slot_mapping(sm_cpu)
        got_sm_str = mirrored.full_slot_mapping(sm_cpu.to(device))
        assert torch.equal(got_sm_str.cpu(), ref_sm_str)

        idx_cpu = torch.tensor([-2, -1, 0, 1, 5, 17, 31], dtype=dtype)
        slots_2d_cpu = torch.randint(0, 500, (2, 64), dtype=dtype)
        ckpt_cpu = torch.tensor([0, 1, 2, 3, 0, 2, 1], dtype=dtype)
        ref_conv = slab.linear_state_indices(idx_cpu, role="conv", slots=slots_2d_cpu)
        got_conv = slab.linear_state_indices(idx_cpu.to(device), role="conv", slots=slots_2d_cpu.to(device))
        assert torch.equal(got_conv.cpu(), ref_conv)
        ref_ssm = slab.linear_state_indices(idx_cpu, role="ssm", slots=slots_2d_cpu, checkpoint_offsets=ckpt_cpu)
        got_ssm = slab.linear_state_indices(
            idx_cpu.to(device),
            role="ssm",
            slots=slots_2d_cpu.to(device),
            checkpoint_offsets=ckpt_cpu.to(device),
        )
        assert torch.equal(got_ssm.cpu(), ref_ssm)

        slots_1d_cpu = torch.randint(0, 500, (64,), dtype=dtype)
        ref_m_conv = mirrored.linear_state_indices(idx_cpu, role="conv", slots=slots_1d_cpu)
        got_m_conv = mirrored.linear_state_indices(idx_cpu.to(device), role="conv", slots=slots_1d_cpu.to(device))
        assert torch.equal(got_m_conv.cpu(), ref_m_conv)
        ref_m_ssm = mirrored.linear_state_indices(idx_cpu, role="ssm", slots=slots_1d_cpu, checkpoint_offsets=ckpt_cpu)
        got_m_ssm = mirrored.linear_state_indices(
            idx_cpu.to(device),
            role="ssm",
            slots=slots_1d_cpu.to(device),
            checkpoint_offsets=ckpt_cpu.to(device),
        )
        assert torch.equal(got_m_ssm.cpu(), ref_m_ssm)

    bt_buf = torch.tensor([[-1, 0, 3, 7], [2, 5, -1, 9]], dtype=torch.int32, device=device)
    bt_out = torch.empty_like(bt_buf)
    sm_buf = torch.tensor([-1, 0, 129, 260], dtype=torch.int32, device=device)
    sm_out = torch.empty_like(sm_buf)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        mirrored.full_block_table(bt_buf, out=bt_out)
        mirrored.full_slot_mapping(sm_buf, out=sm_out)
    torch.npu.synchronize()
    bt_buf.copy_(torch.tensor([[4, -1, 0, 8], [1, 6, 10, -2]], dtype=torch.int32, device=device))
    sm_buf.copy_(torch.tensor([5, -1, 256, 385], dtype=torch.int32, device=device))
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(bt_out.cpu(), mirrored.full_block_table(bt_buf.cpu()))
    assert torch.equal(sm_out.cpu(), mirrored.full_slot_mapping(sm_buf.cpu()))
    del g

    big_sm = torch.zeros((4097,), dtype=torch.int32, device=device)
    assert mod.triton_full_slot_mapping(big_sm, 128, rows=torch.zeros((64,), dtype=torch.int32, device=device)) is None
    assert mod.triton_linear_state_indices_slab(big_sm, torch.zeros((64,), dtype=torch.int32, device=device)) is None
