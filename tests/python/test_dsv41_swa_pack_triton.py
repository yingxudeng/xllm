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
"""Bit-exactness tests for persistent DeepSeek-V4.1 private and prefill SWA packing."""

from __future__ import annotations

import pytest
import torch


def _ref_pack_private_swa(ring: torch.Tensor, kv: torch.Tensor, slots: torch.Tensor, capacity: int) -> torch.Tensor:
    batch, window = slots.shape
    dim = ring.shape[-1]
    flat_ring = ring.reshape(-1, dim)
    cur = kv.reshape(batch, -1, dim)
    width = cur.shape[1]
    out = torch.zeros((batch, capacity, dim), dtype=ring.dtype, device=ring.device)
    for b in range(batch):
        for r in range(window):
            s = int(slots[b, r].item())
            if s >= 0:
                out[b, r] = flat_ring[s]
        out[b, window : window + width] = cur[b]
    return out


def _ref_pack_prefill_swa(
    kv: torch.Tensor, ring: torch.Tensor, table: torch.Tensor, descriptors: torch.Tensor
) -> torch.Tensor:
    pages = descriptors.shape[0]
    block, dim = ring.shape[1], ring.shape[-1]
    flat_ring = ring.reshape(-1, dim)
    table_w = max(1, table.shape[1])
    out = torch.zeros((pages, block, 1, dim), dtype=ring.dtype, device=ring.device)
    for p in range(pages):
        seq, rel_base, hist_start, past, in_start, length = [int(x) for x in descriptors[p].tolist()]
        for r in range(block):
            rel = rel_base + r
            if rel < past:
                pos = hist_start + rel
                phys = max(int(table[seq, (pos // block) % table_w].item()), 0)
                out[p, r, 0] = flat_ring[phys * block + (pos % block)]
            elif rel < length:
                out[p, r, 0] = kv[in_start + rel - past]
    return out


def test_dsv41_private_and_prefill_swa_pack_bit_exact() -> None:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("NPU unavailable")
    from xllm_kernel.ops.attention.dsv41._triton.prefill_swa import pack_prefill_swa
    from xllm_kernel.ops.attention.dsv41._triton.private_swa import pack_private_swa

    device = torch.device(f"npu:{torch_npu.npu.current_device()}")
    torch.manual_seed(41)

    # 1. pack_private_swa: test both B < 8 (ROWS=8) and B >= 8 (ROWS=32), boundary window not divisible by 32, pad=-1.
    for batch, window, width in ((3, 70, 5), (12, 140, 4)):
        dim, capacity = 576, window + width + 16
        ring = torch.randn(32, 128, dim, device=device, dtype=torch.bfloat16)
        kv = torch.randn(batch * width, dim, device=device, dtype=torch.bfloat16)
        slots = torch.randint(-8, 32 * 128, (batch, window), device=device, dtype=torch.int64)
        cache = torch.empty(batch, capacity, dim, device=device, dtype=torch.bfloat16)
        pack_private_swa(ring, kv, slots, cache)
        ref = _ref_pack_private_swa(ring, kv, slots, capacity)
        assert torch.equal(cache[:, : window + width], ref[:, : window + width])

    # Verify NPUGraph capture/replay on pack_private_swa.
    ring_g = torch.randn(16, 128, 576, device=device, dtype=torch.bfloat16)
    kv_g = torch.randn(8 * 4, 576, device=device, dtype=torch.bfloat16)
    slots_g = torch.randint(-4, 16 * 128, (8, 128), device=device, dtype=torch.int64)
    cache_g = torch.empty(8, 256, 576, device=device, dtype=torch.bfloat16)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        pack_private_swa(ring_g, kv_g, slots_g, cache_g)
    kv_g.copy_(torch.randn_like(kv_g))
    graph.replay()
    torch.npu.synchronize()
    ref_g = _ref_pack_private_swa(ring_g, kv_g, slots_g, 256)
    assert torch.equal(cache_g[:, :132], ref_g[:, :132])
    del graph

    # 2. pack_prefill_swa: pure history, boundary split mid-tile, pure current, tail zeroing beyond length.
    block, dim, pages = 128, 576, 9
    ring_p = torch.randn(32, block, dim, device=device, dtype=torch.bfloat16)
    kv_p = torch.randn(pages * block, dim, device=device, dtype=torch.bfloat16)
    table = torch.randint(0, 32, (2, 16), device=device, dtype=torch.int32)
    desc = torch.tensor(
        [
            [0, 0, 12, 500, 0, 900],  # pure history
            [0, 128, 12, 500, 0, 900],  # pure history
            [0, 384, 12, 500, 0, 900],  # straddles past=500 mid-tile (384+116=500)
            [0, 512, 12, 500, 0, 900],  # pure current
            [0, 768, 12, 500, 0, 820],  # pure current with tail beyond length=820
            [1, 0, 0, 13, 200, 95],  # boundary inside first 32-row tile + tail zero
            [1, 128, 0, 0, 200, 128],  # past=0 pure current
            [1, 0, 64, 128, 200, 128],  # exact past=block pure history
            [1, 0, 0, 32, 200, 64],  # boundary on exact 32-row tile edge
        ],
        dtype=torch.int32,
        device=device,
    )
    got_p = pack_prefill_swa(kv_p, ring_p, table, desc)
    ref_p = _ref_pack_prefill_swa(kv_p, ring_p, table, desc)
    assert torch.equal(got_p, ref_p)
    torch.npu.empty_cache()
