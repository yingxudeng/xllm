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

"""Unit tests for fused NPU Triton CSA2 attention KV-gather and window-mask prep."""

from __future__ import annotations

import pytest
import torch

try:
    import torch_npu  # noqa: F401

    HAS_NPU = torch.npu.is_available()
except Exception:
    HAS_NPU = False

pytestmark = pytest.mark.skipif(not HAS_NPU, reason="Ascend NPU is required")


def _reference_prep(
    *,
    swa_flat: torch.Tensor | None,
    swa_bt: torch.Tensor | None,
    swa_bs: int,
    kv_seq: torch.Tensor,
    cmp_flat: torch.Tensor | None,
    cmp_bt: torch.Tensor | None,
    cmp_bs: int,
    seq: int,
    ctx_len: torch.Tensor,
    q_len: int,
    sliding_window: int,
    capacity: int,
    ratio: int,
    topk_seq: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _cache_slots(bt: torch.Tensor, s: int, rows: torch.Tensor, bs: int) -> torch.Tensor:
        cols = torch.div(rows, bs, rounding_mode="floor") % bt.size(1)
        blocks = bt[s, cols].to(torch.int64).clamp_min(0)
        return blocks * bs + rows % bs

    def _picked_row_mask(idxs: torch.Tensor, num_rows: int) -> torch.Tensor:
        valid = (idxs >= 0) & (idxs < num_rows)
        safe_idxs = torch.where(valid, idxs, num_rows)
        wide_mask = torch.zeros(idxs.shape[0], num_rows + 1, dtype=torch.bool, device=idxs.device)
        wide_mask.scatter_(1, safe_idxs, valid)
        return wide_mask[:, :num_rows]

    def _window_visible_idxs(pos: torch.Tensor, cpos: torch.Tensor, win: int) -> torch.Tensor:
        window_lo = torch.clamp(pos - win + 1, min=0)
        valid = (cpos.unsqueeze(0) >= window_lo.unsqueeze(-1)) & (cpos.unsqueeze(0) <= pos.unsqueeze(-1))
        cols = torch.arange(cpos.numel(), device=cpos.device)
        return torch.where(valid, cols, -1)

    device = kv_seq.device
    prev_ctx = ctx_len - q_len
    ring_pos = (prev_ctx - sliding_window) + torch.arange(sliding_window, device=device)
    if swa_flat is not None and swa_bt is not None:
        ring_rows = swa_flat.index_select(0, _cache_slots(swa_bt, seq, ring_pos.clamp_min(0), swa_bs))
    else:
        ring_rows = kv_seq.new_zeros((sliding_window, kv_seq.size(-1)))
    ring_rows.masked_fill_((ring_pos < 0).unsqueeze(-1), 0)
    kv_seq_m = torch.where(ctx_len > 0, kv_seq, 0)
    positions_seq = prev_ctx + torch.arange(q_len, device=device)
    col_pos = torch.cat((ring_pos, positions_seq), dim=0)
    window_idxs = _window_visible_idxs(positions_seq, col_pos, sliding_window)

    if capacity > 0 and cmp_flat is not None and cmp_bt is not None and topk_seq is not None:
        compressed_rows = torch.arange(capacity, device=device)
        compress_kv = cmp_flat.index_select(0, _cache_slots(cmp_bt, seq, compressed_rows, cmp_bs))
        committed = torch.div(ctx_len, ratio, rounding_mode="floor")
        valid_rows = compressed_rows < committed
        compress_kv.masked_fill_(~valid_rows.unsqueeze(-1), 0)
        kv_cat = torch.cat((ring_rows, kv_seq_m, compress_kv), dim=0)
        idxs = torch.cat((window_idxs, topk_seq), dim=-1)
    else:
        kv_cat = torch.cat((ring_rows, kv_seq_m), dim=0)
        idxs = window_idxs
    return kv_cat.to(torch.float32), _picked_row_mask(idxs, kv_cat.size(0))


@pytest.mark.parametrize(
    ("q_len", "sliding_window", "capacity", "topk", "prev_ctx", "has_swa", "dtype"),
    [
        (1, 512, 1024, 512, 4096, True, torch.bfloat16),
        (4, 512, 2048, 512, 8192, True, torch.bfloat16),
        (64, 512, 4096, 512, 12000, True, torch.bfloat16),
        (64, 512, 0, 0, 200, True, torch.bfloat16),
        (16, 256, 512, 128, 0, True, torch.float16),
        (4, 512, 1024, 256, -4, True, torch.bfloat16),  # ctx_len == 0 empty DP dummy
        (8, 256, 512, 64, 100, False, torch.bfloat16),  # swa_flat is None
        (8, 0, 256, 64, 1024, True, torch.bfloat16),  # sliding_window == 0
    ],
)
def test_fused_csa2_attention_prep_matches_reference(
    q_len: int,
    sliding_window: int,
    capacity: int,
    topk: int,
    prev_ctx: int,
    has_swa: bool,
    dtype: torch.dtype,
) -> None:
    from xllm.python.kernels_npu.triton.csa2_attention_prep import fused_csa2_attention_prep

    device = torch.device("npu:0")
    torch.manual_seed(17)
    head_dim = 576
    swa_bs = 128
    cmp_bs = 128
    ratio = 4

    swa_cache = torch.randn((32, swa_bs, head_dim), dtype=dtype, device=device)
    cmp_cache = torch.randn((64, cmp_bs, head_dim), dtype=dtype, device=device)
    swa_bt = torch.randint(1, 32, (2, 128), dtype=torch.int32, device=device) if has_swa else None
    cmp_bt = torch.randint(0, 63, (2, 128), dtype=torch.int32, device=device) if capacity > 0 else None
    # Poison unwritten slots (block 0 when prev_ctx <= 0 and uncommitted tail blocks) with NaN/Inf.
    if prev_ctx <= 0:
        swa_cache[0, :] = float("nan")
        if swa_bt is not None:
            swa_bt[:, 0] = 0
    if capacity > 0 and cmp_bt is not None:
        committed = max((prev_ctx + q_len) // ratio, 0)
        unwritten_col = committed // cmp_bs + 1
        if unwritten_col < cmp_bt.size(1):
            cmp_cache[63, :] = float("inf")
            cmp_bt[:, unwritten_col:] = 63

    swa_flat = swa_cache.view(-1, head_dim) if has_swa else None
    cmp_flat = cmp_cache.view(-1, head_dim) if capacity > 0 else None

    ctx_len = torch.tensor(prev_ctx + q_len, dtype=torch.int64, device=device)
    kv_seq = torch.randn((q_len, head_dim), dtype=dtype, device=device)
    num_rows = sliding_window + q_len + capacity
    if capacity > 0:
        topk_seq = torch.randint(-2, num_rows + 3, (q_len, topk), dtype=torch.int64, device=device)
    else:
        topk_seq = None

    ref_kv, ref_mask = _reference_prep(
        swa_flat=swa_flat,
        swa_bt=swa_bt,
        swa_bs=swa_bs,
        kv_seq=kv_seq,
        cmp_flat=cmp_flat,
        cmp_bt=cmp_bt,
        cmp_bs=cmp_bs,
        seq=1,
        ctx_len=ctx_len,
        q_len=q_len,
        sliding_window=sliding_window,
        capacity=capacity,
        ratio=ratio,
        topk_seq=topk_seq,
    )
    got_kv, got_mask = fused_csa2_attention_prep(
        swa_flat=swa_flat,
        swa_bt_row=swa_bt[1] if swa_bt is not None else None,
        swa_bs=swa_bs,
        kv_seq=kv_seq,
        cmp_flat=cmp_flat,
        cmp_bt_row=cmp_bt[1] if cmp_bt is not None else None,
        cmp_bs=cmp_bs,
        ctx_len=ctx_len,
        q_len=q_len,
        sliding_window=sliding_window,
        capacity=capacity,
        ratio=ratio,
        topk_seq=topk_seq,
    )

    assert not torch.isnan(got_kv).any()
    assert torch.equal(got_kv, ref_kv)
    assert torch.equal(got_mask, ref_mask)


def test_fused_csa2_attention_prep_npu_graph() -> None:
    from xllm.python.kernels_npu.triton.csa2_attention_prep import fused_csa2_attention_prep

    device = torch.device("npu:0")
    torch.manual_seed(3)
    head_dim = 576
    swa_bs = 128
    cmp_bs = 128
    q_len = 4
    sliding_window = 512
    capacity = 1024
    topk = 256
    ratio = 4

    swa_flat = torch.randn((32 * swa_bs, head_dim), dtype=torch.bfloat16, device=device)
    swa_bt = torch.randint(0, 32, (1, 128), dtype=torch.int32, device=device)
    cmp_flat = torch.randn((32 * cmp_bs, head_dim), dtype=torch.bfloat16, device=device)
    cmp_bt = torch.randint(0, 32, (1, 128), dtype=torch.int32, device=device)
    ctx_len = torch.tensor(2048, dtype=torch.int64, device=device)
    kv_seq = torch.randn((q_len, head_dim), dtype=torch.bfloat16, device=device)
    num_rows = sliding_window + q_len + capacity
    topk_seq = torch.randint(sliding_window + q_len, num_rows, (q_len, topk), dtype=torch.int64, device=device)

    # Warmup before capture
    fused_csa2_attention_prep(
        swa_flat=swa_flat,
        swa_bt_row=swa_bt[0],
        swa_bs=swa_bs,
        kv_seq=kv_seq,
        cmp_flat=cmp_flat,
        cmp_bt_row=cmp_bt[0],
        cmp_bs=cmp_bs,
        ctx_len=ctx_len,
        q_len=q_len,
        sliding_window=sliding_window,
        capacity=capacity,
        ratio=ratio,
        topk_seq=topk_seq,
    )

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        got_kv, got_mask = fused_csa2_attention_prep(
            swa_flat=swa_flat,
            swa_bt_row=swa_bt[0],
            swa_bs=swa_bs,
            kv_seq=kv_seq,
            cmp_flat=cmp_flat,
            cmp_bt_row=cmp_bt[0],
            cmp_bs=cmp_bs,
            ctx_len=ctx_len,
            q_len=q_len,
            sliding_window=sliding_window,
            capacity=capacity,
            ratio=ratio,
            topk_seq=topk_seq,
        )

    # Mutate ctx_len and kv_seq before replay to confirm dynamic replay correctness.
    ctx_len.fill_(516)
    kv_seq.copy_(torch.randn_like(kv_seq))
    g.replay()
    torch.npu.synchronize()

    ref_kv, ref_mask = _reference_prep(
        swa_flat=swa_flat,
        swa_bt=swa_bt,
        swa_bs=swa_bs,
        kv_seq=kv_seq,
        cmp_flat=cmp_flat,
        cmp_bt=cmp_bt,
        cmp_bs=cmp_bs,
        seq=0,
        ctx_len=ctx_len,
        q_len=q_len,
        sliding_window=sliding_window,
        capacity=capacity,
        ratio=ratio,
        topk_seq=topk_seq,
    )
    assert torch.equal(got_kv, ref_kv)
    assert torch.equal(got_mask, ref_mask)
    del g
    torch.npu.empty_cache()
