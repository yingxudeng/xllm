"""Tests for GLM-5.3 Ascend Triton compressed kPool cache update kernels."""

from __future__ import annotations

import pytest
import torch

from xllm.python.models.glm5_next_kpool import update_compressed_kpool


def _run_cpu_ref(
    raw_k,
    gate,
    valid,
    pos,
    cache,
    tail,
    rids,
    wids,
    bt,
    qlens,
    ape,
    rate,
    *,
    graph_mode: bool,
):
    c = cache.cpu().clone()
    t = tail.cpu().clone()
    update_compressed_kpool(
        raw_k.cpu(),
        gate.cpu(),
        valid.cpu(),
        pos.cpu(),
        c,
        t,
        rids.cpu(),
        wids.cpu(),
        bt.cpu(),
        qlens,
        ape.cpu(),
        rate,
        graph_mode=graph_mode,
    )
    return c, t


def test_kpool_update_cpu_reference_unchanged() -> None:
    torch.manual_seed(0)
    D, rate, pool_bs, tail_cap = 16, 4, 4, 4
    cache = torch.zeros(4, pool_bs, 1, D)
    tail = torch.full((4, 2, tail_cap, D), float("-inf"))
    tail[:, 0] = 0.0
    raw_k = torch.randn(4, D)
    gate = torch.randn(4, D)
    valid = torch.ones(4, dtype=torch.bool)
    pos = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    bt = torch.tensor([[0, 1]], dtype=torch.int32)
    ids = torch.tensor([1], dtype=torch.int32)
    ape = torch.randn(rate, D)
    update_compressed_kpool(raw_k, gate, valid, pos, cache, tail, ids, ids, bt, [4], ape, rate)
    assert torch.isfinite(cache[0, 0, 0]).all()


def test_kpool_update_npu_triton_parity_and_edge_cases() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU not available")

    device = torch.device("npu:0")
    torch.manual_seed(5)
    D, rate, pool_bs, tail_cap, num_slots, num_blocks = 128, 4, 32, 4, 40, 64

    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for B, K, distinct, bt_per_token in (
            (1, 1, False, False),
            (8, 1, False, False),
            (8, 4, False, True),
            (8, 4, True, False),
        ):
            T = B * K
            cache0 = torch.randn(num_blocks, pool_bs, 1, D, dtype=dtype, device=device)
            tail0 = torch.randn(num_slots, 2, tail_cap, D, dtype=dtype, device=device)
            # Inject an invalid tail slot (-inf gate) to verify old_valid filtering.
            tail0[2, 1, 0, :] = float("-inf")
            raw_k = torch.randn(T, D, dtype=dtype, device=device)
            gate = torch.randn(T, D, dtype=dtype, device=device)
            base_pos = torch.randint(3, 128, (B,), dtype=torch.int64, device=device)
            pos = (base_pos[:, None] + torch.arange(K, device=device)[None, :]).reshape(-1)
            valid = torch.ones(T, dtype=torch.bool, device=device)
            if T >= 4:
                valid[1] = False
                if B >= 4:
                    pos[(B - 1) * K : B * K] = -1  # full padding request
            bt_rows = T if bt_per_token else B
            bt = torch.randint(0, num_blocks, (bt_rows, 8), dtype=torch.int32, device=device)
            rids = torch.arange(1, B + 1, dtype=torch.int32, device=device)
            if B >= 4:
                rids[0] = 0  # inactive slot
            wids = (rids + B) if distinct else rids
            if distinct and B >= 4:
                wids[0] = 0
            ape = torch.randn(rate, D, dtype=dtype, device=device)
            qlens = [K] * B

            c_got, t_got = cache0.clone(), tail0.clone()
            update_compressed_kpool(
                raw_k, gate, valid, pos, c_got, t_got, rids, wids, bt, qlens, ape, rate, graph_mode=True
            )
            c_ref, t_ref = _run_cpu_ref(
                raw_k, gate, valid, pos, cache0, tail0, rids, wids, bt, qlens, ape, rate, graph_mode=True
            )
            assert torch.equal(t_got.cpu(), t_ref)
            assert torch.allclose(c_got.cpu().float(), c_ref.float(), atol=2e-2, rtol=2e-2)

    # Non-uniform query_lens fallback parity check.
    cache0 = torch.randn(8, 8, 1, D, dtype=torch.bfloat16, device=device)
    tail0 = torch.randn(8, 2, tail_cap, D, dtype=torch.bfloat16, device=device)
    raw_k = torch.randn(5, D, dtype=torch.bfloat16, device=device)
    gate = torch.randn(5, D, dtype=torch.bfloat16, device=device)
    valid = torch.ones(5, dtype=torch.bool, device=device)
    pos = torch.tensor([0, 1, 2, 3, 7], dtype=torch.int64, device=device)
    bt = torch.zeros(2, 4, dtype=torch.int32, device=device)
    rids = torch.tensor([1, 2], dtype=torch.int32, device=device)
    ape = torch.randn(rate, D, dtype=torch.bfloat16, device=device)
    c_got, t_got = cache0.clone(), tail0.clone()
    update_compressed_kpool(raw_k, gate, valid, pos, c_got, t_got, rids, rids, bt, [4, 1], ape, rate)
    c_ref, t_ref = _run_cpu_ref(
        raw_k, gate, valid, pos, cache0, tail0, rids, rids, bt, [4, 1], ape, rate, graph_mode=False
    )
    assert torch.equal(t_got.cpu(), t_ref)
    assert torch.allclose(c_got.cpu().float(), c_ref.float(), atol=2e-2, rtol=2e-2)
