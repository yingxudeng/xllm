# Copyright 2026 The xLLM Authors. All Rights Reserved.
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
# ==============================================================================
"""Tests for fast-skip compact KPool Triton compression on NPU."""

from __future__ import annotations

import pytest
import torch


def _reference_kpool_update(
    raw_k: torch.Tensor,
    gate: torch.Tensor,
    valid: torch.Tensor,
    positions: torch.Tensor,
    pool_cache: torch.Tensor,
    tail_cache: torch.Tensor,
    tail_ids: torch.Tensor,
    block_table: torch.Tensor,
    query_len: int,
    ape: torch.Tensor,
    rate: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    pc = pool_cache.clone()
    tc = tail_cache.clone()
    num_reqs = raw_k.shape[0] // query_len
    tail_cap = tc.shape[2]
    pool_bs = pc.shape[1]
    for r in range(num_reqs):
        tid = int(tail_ids[r].item())
        if tid <= 0 or tid >= tc.shape[0]:
            continue
        q0 = r * query_len
        p0 = int(positions[q0].item())
        first_off = (rate - 1 - p0 % rate) % rate
        for pool_idx in range((query_len + rate - 1) // rate):
            comp_off = first_off + pool_idx * rate
            if comp_off >= query_len:
                continue
            comp_pos = int(positions[q0 + comp_off].item())
            if comp_pos != p0 + comp_off or comp_pos < rate - 1 or (comp_pos + 1) % rate != 0:
                continue
            keys, logits = [], []
            all_valid = True
            for m in range(rate):
                mpos = comp_pos - (rate - 1 - m)
                coff = mpos - p0
                from_cur = 0 <= coff < query_len and int(positions[q0 + coff].item()) == mpos
                if from_cur:
                    mv = mpos >= 0 and bool(valid[q0 + coff].item())
                    mk = raw_k[q0 + coff].float()
                    mg = gate[q0 + coff].float() if mv else torch.full_like(mk, float("-inf"))
                else:
                    trow = max(mpos, 0) % tail_cap
                    mk = tc[tid, 0, trow].float()
                    mg_raw = tc[tid, 1, trow].float()
                    mv = mpos >= 0 and float(mg_raw[0].item()) != float("-inf")
                    mg = mg_raw if mv else torch.full_like(mk, float("-inf"))
                all_valid = all_valid and mv
                keys.append(mk)
                logits.append(mg + ape[m].float() if mv else torch.full_like(mk, float("-inf")))
            if not all_valid:
                continue
            l_stack = torch.stack(logits, dim=0)
            weights = torch.softmax(l_stack, dim=0).to(torch.bfloat16).float()
            acc = torch.zeros_like(keys[0])
            for m in range(rate):
                acc += (weights[m] * keys[m]).to(torch.bfloat16).float()
            pid = comp_pos // rate
            lb = pid // pool_bs
            if lb < block_table.shape[1]:
                pb = int(block_table[r, lb].item())
                if 0 <= pb < pc.shape[0]:
                    pc[pb, pid % pool_bs, 0] = acc.to(torch.bfloat16)
        for qoff in range(query_len):
            row = q0 + qoff
            pos = int(positions[row].item())
            if pos >= 0:
                trow = pos % tail_cap
                if bool(valid[row].item()):
                    tc[tid, 0, trow] = raw_k[row]
                    tc[tid, 1, trow] = gate[row]
                else:
                    tc[tid, 0, trow] = 0
                    tc[tid, 1, trow] = float("-inf")
    return pc, tc


def test_kpool_compress_fast_skip_exact_and_graph() -> None:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("NPU unavailable")
    from xllm.python.kernels_npu.triton.kpool_compress import update_compact_kpool

    device = torch.device(f"npu:{torch_npu.npu.current_device()}")
    torch.manual_seed(67)

    # Test RATE=16 Q=1 (none, partial, and 100% completion + pad tail_id=0) and RATE=4 Q=8 (multi-pool completion + invalid rows).
    for rate, qlen, batch in ((16, 1, 16), (16, 4, 8), (4, 8, 6)):
        dim = 128
        raw_k = torch.randn(batch * qlen, dim, device=device, dtype=torch.bfloat16)
        gate = torch.randn(batch * qlen, dim, device=device, dtype=torch.bfloat16) * 0.5
        valid = torch.ones(batch * qlen, device=device, dtype=torch.bool)
        if qlen > 1:
            valid[1::qlen] = False  # exercise invalid token masking
        pos = torch.zeros(batch, qlen, device=device, dtype=torch.int32)
        for b in range(batch):
            base = (rate * 2 - 1) if (b % 3 == 0) else (rate + 3)
            for q in range(qlen):
                pos[b, q] = base + q
        pos_flat = pos.view(-1)
        pc0 = torch.zeros(batch * 4, 32, 1, dim, device=device, dtype=torch.bfloat16)
        tc0 = torch.randn(batch + 2, 2, rate + qlen, dim, device=device, dtype=torch.bfloat16)
        if batch >= 4:
            tc0[3, 1, 0, 0] = float("-inf")  # exercise invalid historical tail marker
        tids = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
        tids[-1] = 0  # padding request
        bt = torch.arange(batch * 4, device=device, dtype=torch.int32).view(batch, 4)
        ape = torch.randn(rate, dim, device=device, dtype=torch.bfloat16) * 0.2

        pc_got, tc_got = pc0.clone(), tc0.clone()
        update_compact_kpool(raw_k, gate, valid, pos_flat, pc_got, tc_got, tids, bt, qlen, ape, rate)
        pc_ref, tc_ref = _reference_kpool_update(raw_k, gate, valid, pos_flat, pc0, tc0, tids, bt, qlen, ape, rate)
        assert torch.equal(tc_got, tc_ref)
        torch.testing.assert_close(pc_got, pc_ref, atol=2e-2, rtol=2e-2)

    # Verify NPUGraph capture and replay.
    raw_k = torch.randn(16, 128, device=device, dtype=torch.bfloat16)
    gate = torch.randn(16, 128, device=device, dtype=torch.bfloat16) * 0.5
    valid = torch.ones(16, device=device, dtype=torch.bool)
    pos = torch.full((16,), 31, device=device, dtype=torch.int32)  # 100% completion
    pc_base = torch.zeros(64, 32, 1, 128, device=device, dtype=torch.bfloat16)
    tc_base = torch.randn(18, 2, 17, 128, device=device, dtype=torch.bfloat16)
    tids = torch.arange(1, 17, device=device, dtype=torch.int32)
    bt = torch.arange(64, device=device, dtype=torch.int32).view(16, 4)
    ape = torch.randn(16, 128, device=device, dtype=torch.bfloat16) * 0.2

    pc_g, tc_g = pc_base.clone(), tc_base.clone()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        update_compact_kpool(raw_k, gate, valid, pos, pc_g, tc_g, tids, bt, 1, ape, 16)
    raw_k.copy_(torch.randn_like(raw_k))
    pc_g.copy_(pc_base)
    tc_g.copy_(tc_base)
    graph.replay()
    torch.npu.synchronize()
    pc_e, tc_e = pc_base.clone(), tc_base.clone()
    update_compact_kpool(raw_k, gate, valid, pos, pc_e, tc_e, tids, bt, 1, ape, 16)
    assert torch.equal(pc_g, pc_e)
    assert torch.equal(tc_g, tc_e)
    del graph
    torch.npu.empty_cache()
