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
"""Tests for persistent DeepSeek-V4.1 Triton prefill and private SWA kernels."""

from __future__ import annotations

import pytest
import torch
from xllm_kernel.ops.attention.dsv41._triton.prefill_swa import pack_prefill_swa
from xllm_kernel.ops.attention.dsv41._triton.private_swa import pack_private_swa, private_swa_metadata


def _npu_device() -> torch.device:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("NPU unavailable")
    return torch.device(f"npu:{torch_npu.npu.current_device()}")


def _ref_pack_prefill_swa(
    kv: torch.Tensor, ring: torch.Tensor, table: torch.Tensor, descriptors: torch.Tensor
) -> torch.Tensor:
    pages = descriptors.size(0)
    block, dim = ring.size(1), ring.size(-1)
    ring_flat = ring.reshape(-1, dim)
    out = torch.zeros((pages, block, 1, dim), dtype=ring.dtype, device=ring.device)
    table_w = max(1, table.size(1))
    for p in range(pages):
        seq, rel_base, hist_start, past, in_start, length = [int(v) for v in descriptors[p].tolist()]
        for r in range(block):
            rel = rel_base + r
            if rel < past:
                pos = hist_start + rel
                col = (pos // block) % table_w
                phys = max(int(table[seq, col].item()), 0)
                slot = phys * block + (pos % block)
                out[p, r, 0] = ring_flat[slot]
            elif rel < length:
                out[p, r, 0] = kv[in_start + rel - past]
    return out


def _ref_private_swa_metadata(
    seq_lens: torch.Tensor, table: torch.Tensor, width: int, window: int, block: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = seq_lens.numel()
    pages = (window + width + block - 1) // block
    topk = ((window + width + 127) // 128) * 128
    span = window + width
    slots = torch.full((batch, window), -1, dtype=torch.int64, device=seq_lens.device)
    positions = torch.full((batch * width, 1, topk), -1, dtype=torch.int32, device=seq_lens.device)
    lengths = torch.empty((batch * width, 1), dtype=torch.int32, device=seq_lens.device)
    seq_lengths = torch.empty((batch,), dtype=torch.int32, device=seq_lens.device)
    private_pages = torch.empty((batch, pages), dtype=torch.int32, device=seq_lens.device)
    cols = max(1, table.size(1))
    for owner in range(batch):
        length = int(seq_lens[owner].item())
        prefix = length - width
        for lane in range(window):
            hist = prefix - window + lane
            if hist >= 0:
                phys = max(int(table[owner, (hist // block) % cols].item()), 0)
                slots[owner, lane] = phys * block + (hist % block)
        for p in range(pages):
            private_pages[owner, p] = owner * pages + p
        seq_lengths[owner] = span if length > 0 else 0
        start = min(max(window - prefix, 0), span)
        for q in range(width):
            row = owner * width + q
            lengths[row, 0] = span - start
            if length > 0:
                for lane in range(topk):
                    pos = start + lane
                    if pos < span:
                        positions[row, 0, lane] = pos
    return slots, positions, lengths, seq_lengths, private_pages


def _ref_pack_private_swa(ring: torch.Tensor, kv: torch.Tensor, slots: torch.Tensor, capacity: int) -> torch.Tensor:
    batch, window = slots.shape
    dim = ring.size(-1)
    current = kv.view(batch, -1, dim)
    width = current.size(1)
    ring_flat = ring.reshape(-1, dim)
    out = torch.zeros((batch, capacity, dim), dtype=ring.dtype, device=ring.device)
    for owner in range(batch):
        for r in range(window):
            s = int(slots[owner, r].item())
            if s >= 0:
                out[owner, r] = ring_flat[s]
        for q in range(width):
            out[owner, window + q] = current[owner, q]
    return out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dim", [256, 512])
def test_pack_prefill_swa_exact_mixed_and_boundary_pages(dtype: torch.dtype, dim: int) -> None:
    device = _npu_device()
    torch.manual_seed(7)
    block = 128
    ring = torch.randn((32, block, 1, dim), dtype=dtype, device=device)
    # Mix pure-history, mixed-boundary, pure-current, and partially filled tail pages.
    specs = [(0, 140, 200), (1, 0, 75), (2, 256, 13)]
    total_cur = sum(cur for _, _, cur in specs)
    kv = torch.randn((total_cur, dim), dtype=dtype, device=device)
    table = torch.randint(0, 32, (len(specs), 5), dtype=torch.int32, device=device)
    descs = []
    in_off = 0
    for seq, past, cur in specs:
        tot = past + cur
        npages = (tot + block - 1) // block
        for p in range(npages):
            descs.append([seq, p * block, 17, past, in_off, tot])
        in_off += cur
    descriptors = torch.tensor(descs, dtype=torch.int32, device=device)
    got = pack_prefill_swa(kv, ring, table, descriptors)
    ref = _ref_pack_prefill_swa(kv, ring, table, descriptors)
    assert torch.equal(got, ref)


def test_pack_prefill_swa_empty() -> None:
    device = _npu_device()
    ring = torch.empty((4, 128, 1, 512), dtype=torch.bfloat16, device=device)
    kv = torch.empty((0, 512), dtype=torch.bfloat16, device=device)
    table = torch.empty((1, 4), dtype=torch.int32, device=device)
    descriptors = torch.empty((0, 6), dtype=torch.int32, device=device)
    out = pack_prefill_swa(kv, ring, table, descriptors)
    assert out.shape == (0, 128, 1, 512)


@pytest.mark.parametrize("batch,window,width", [(1, 512, 4), (7, 512, 4), (16, 1024, 8), (64, 512, 4)])
def test_private_swa_metadata_exact_including_short_and_zero_seqs(batch: int, window: int, width: int) -> None:
    device = _npu_device()
    torch.manual_seed(13)
    block = 128
    seq_lens = torch.randint(0, window + 300, (batch,), dtype=torch.int32, device=device)
    seq_lens[0] = 0
    if batch > 1:
        seq_lens[1] = width
    if batch > 2:
        seq_lens[2] = width + 5
    table = torch.randint(0, 64, (batch, 12), dtype=torch.int32, device=device)
    got = private_swa_metadata(seq_lens, table, width, window, block)
    ref = _ref_private_swa_metadata(seq_lens, table, width, window, block)
    for g, r in zip(got, ref):
        assert torch.equal(g, r)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batch,window,width", [(1, 512, 4), (5, 512, 4), (16, 1024, 8)])
def test_pack_private_swa_exact_and_non_aligned_boundary(
    dtype: torch.dtype, batch: int, window: int, width: int
) -> None:
    device = _npu_device()
    torch.manual_seed(19)
    block, dim = 128, 512
    ring = torch.randn((32, block, 1, dim), dtype=dtype, device=device)
    kv = torch.randn((batch, width, dim), dtype=dtype, device=device)
    slots = torch.randint(-8, 32 * block, (batch, window), dtype=torch.int64, device=device)
    cap = ((window + width + block - 1) // block) * block
    got = torch.empty((batch, cap, dim), dtype=dtype, device=device)
    pack_private_swa(ring, kv, slots, got)
    ref = _ref_pack_private_swa(ring, kv, slots, cap)
    assert torch.equal(got[:, : window + width], ref[:, : window + width])


def test_private_swa_npu_graph_capture_and_replay() -> None:
    device = _npu_device()
    torch.manual_seed(29)
    batch, window, width, block, dim = 8, 512, 4, 128, 512
    seq_lens = torch.randint(width, 1000, (batch,), dtype=torch.int32, device=device)
    table = torch.randint(0, 32, (batch, 8), dtype=torch.int32, device=device)
    ring = torch.randn((32, block, 1, dim), dtype=torch.bfloat16, device=device)
    kv = torch.randn((batch, width, dim), dtype=torch.bfloat16, device=device)
    cap = ((window + width + block - 1) // block) * block
    cache = torch.empty((batch, cap, dim), dtype=torch.bfloat16, device=device)

    # Warmup compile before capture.
    slots_w, *_ = private_swa_metadata(seq_lens, table, width, window, block)
    pack_private_swa(ring, kv, slots_w, cache)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        slots_g, pos_g, len_g, seq_g, pages_g = private_swa_metadata(seq_lens, table, width, window, block)
        pack_private_swa(ring, kv, slots_g, cache)

    seq_lens.copy_(torch.randint(0, 1200, (batch,), dtype=torch.int32, device=device))
    kv.copy_(torch.randn_like(kv))
    graph.replay()
    torch.npu.synchronize()

    ref_meta = _ref_private_swa_metadata(seq_lens, table, width, window, block)
    for g, r in zip((slots_g, pos_g, len_g, seq_g, pages_g), ref_meta):
        assert torch.equal(g, r)
    ref_cache = _ref_pack_private_swa(ring, kv, slots_g, cap)
    assert torch.equal(cache[:, : window + width], ref_cache[:, : window + width])
    del graph
    torch.npu.empty_cache()
