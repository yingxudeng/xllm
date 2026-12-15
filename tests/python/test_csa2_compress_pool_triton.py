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

"""Unit tests for NPU Triton fused CSA2 online-softmax compression pooling."""

from __future__ import annotations

import pytest
import torch

from xllm.python.kernels_npu.triton.csa2_compress_pool import fused_csa2_compress_pool


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401

        return torch.npu.is_available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")


def _reference_compress_pool(
    kv_seq: torch.Tensor,
    score_seq: torch.Tensor,
    kv_state_flat: torch.Tensor | None,
    score_state_flat: torch.Tensor | None,
    bt_row: torch.Tensor | None,
    prev_ctx: torch.Tensor,
    group_idx: torch.Tensor,
    ratio: int,
    block_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    q_len = kv_seq.size(0)
    member_pos = group_idx.unsqueeze(-1) * ratio + torch.arange(ratio, device=kv_seq.device)
    in_chunk = (member_pos >= prev_ctx).unsqueeze(-1)
    member_row = (member_pos - prev_ctx).clamp(0, q_len - 1)
    if kv_state_flat is not None and score_state_flat is not None:
        positions = member_pos.clamp_min(0)
        if bt_row is not None:
            cols = torch.div(positions, block_size, rounding_mode="floor") % bt_row.numel()
            blocks = bt_row[cols].to(torch.int64).clamp_min(0)
            parked_slot = blocks * block_size + positions % block_size
        else:
            parked_slot = positions % block_size
        member_kv = torch.where(in_chunk, kv_seq[member_row], kv_state_flat[parked_slot])
        member_score = torch.where(in_chunk, score_seq[member_row], score_state_flat[parked_slot])
    else:
        member_kv = kv_seq[member_row]
        member_score = score_seq[member_row]
    gate = member_score.float().softmax(dim=1)
    return (member_kv.float() * gate).sum(dim=1).to(out_dtype)


@pytest.mark.parametrize(
    ("ratio", "q_len", "prev_val", "with_state", "with_bt"),
    [
        (4, 1, 1023, True, True),
        (4, 4, 1021, True, True),
        (4, 19, 1022, True, False),
        (4, 32, 0, False, False),
        (4, 1, 0, True, True),  # negative prev_ctx / boundary clamp
        (128, 1, 1023, True, True),
        (128, 256, 1020, True, True),
    ],
)
def test_fused_csa2_compress_pool_matches_fp32_reference(
    ratio: int,
    q_len: int,
    prev_val: int,
    with_state: bool,
    with_bt: bool,
) -> None:
    torch.manual_seed(ratio * 100 + q_len + prev_val)
    dim = 576
    block_size = 128
    kv_seq = torch.randn((q_len, dim), device="npu", dtype=torch.bfloat16)
    score_seq = torch.randn((q_len, dim), device="npu", dtype=torch.bfloat16)
    kv_state = torch.randn((16 * block_size, dim), device="npu", dtype=torch.bfloat16) if with_state else None
    score_state = torch.randn((16 * block_size, dim), device="npu", dtype=torch.bfloat16) if with_state else None
    bt_row = torch.arange(16, device="npu", dtype=torch.int32) if (with_state and with_bt) else None
    prev_ctx = torch.tensor(prev_val, device="npu", dtype=torch.int64)
    cap = q_len // ratio + 1
    group_idx = torch.div(prev_ctx, ratio, rounding_mode="floor") + torch.arange(cap, device="npu", dtype=torch.int64)

    ref = _reference_compress_pool(
        kv_seq, score_seq, kv_state, score_state, bt_row, prev_ctx, group_idx, ratio, block_size, torch.bfloat16
    )
    out = fused_csa2_compress_pool(
        kv_seq, score_seq, kv_state, score_state, bt_row, prev_ctx, group_idx, ratio, block_size, torch.bfloat16
    )
    torch.npu.synchronize()
    assert out.dtype == torch.bfloat16
    assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2)


def test_fused_csa2_compress_pool_npu_graph() -> None:
    torch.manual_seed(193)
    dim, ratio, q_len, block_size = 576, 4, 16, 128
    kv_seq = torch.randn((q_len, dim), device="npu", dtype=torch.bfloat16)
    score_seq = torch.randn((q_len, dim), device="npu", dtype=torch.bfloat16)
    kv_state = torch.randn((16 * block_size, dim), device="npu", dtype=torch.bfloat16)
    score_state = torch.randn((16 * block_size, dim), device="npu", dtype=torch.bfloat16)
    bt_row = torch.arange(16, device="npu", dtype=torch.int32)
    prev_ctx = torch.tensor(1022, device="npu", dtype=torch.int64)
    group_idx = torch.div(prev_ctx, ratio, rounding_mode="floor") + torch.arange(
        q_len // ratio + 1, device="npu", dtype=torch.int64
    )

    ref = fused_csa2_compress_pool(
        kv_seq, score_seq, kv_state, score_state, bt_row, prev_ctx, group_idx, ratio, block_size, torch.bfloat16
    )
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out_g = fused_csa2_compress_pool(
            kv_seq, score_seq, kv_state, score_state, bt_row, prev_ctx, group_idx, ratio, block_size, torch.bfloat16
        )
    torch.npu.synchronize()
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(out_g, ref)
    del g
    torch.npu.empty_cache()
