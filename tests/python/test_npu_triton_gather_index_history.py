"""Tests for fused Ascend NPU Triton gather_index_history."""

from __future__ import annotations

import pytest
import torch

from xllm.python.kernels_npu.triton.gather_index_history import (
    supports_triton_gather_index_history,
    triton_gather_index_history,
)


def _ref_gather_index_history(
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    num_seqs: int,
    max_kv: int,
) -> torch.Tensor:
    block_size = index_cache.shape[1]
    width = index_cache.shape[-1]
    device = index_cache.device
    flat = index_cache.view(-1, width)
    bt = block_table[:num_seqs].to(torch.int64)
    kv_lens = kv_seq_lens[:num_seqs].to(torch.int64)
    out = torch.zeros(num_seqs, max_kv, width, dtype=index_cache.dtype, device=device)
    for b in range(num_seqs):
        kl = min(int(kv_lens[b].item()), max_kv)
        if kl <= 0:
            continue
        n_full = kl // block_size
        tail = kl - n_full * block_size
        rows = []
        blk = bt[b]
        if n_full > 0:
            slot_ids = (blk[:n_full, None] * block_size + torch.arange(block_size, device=device)[None, :]).reshape(-1)
            rows.append(flat.index_select(0, slot_ids))
        if tail > 0:
            last_blk = int(blk[n_full].item())
            slot_ids = last_blk * block_size + torch.arange(tail, device=device)
            rows.append(flat.index_select(0, slot_ids))
        out[b, :kl] = torch.cat(rows, dim=0) if len(rows) > 1 else rows[0]
    return out


def test_gather_index_history_cpu_unsupported() -> None:
    cache = torch.randn(8, 16, 1, 257, dtype=torch.bfloat16)
    bt = torch.zeros(2, 4, dtype=torch.int32)
    kvl = torch.tensor([10, 5], dtype=torch.int32)
    assert not supports_triton_gather_index_history(cache, bt, kvl, 2, 16)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_gather_index_history_npu_triton_bit_exact() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(41)
    for B, max_kv, bs, width, dtype in [
        (1, 512, 128, 257, torch.bfloat16),
        (4, 300, 128, 257, torch.bfloat16),
        (16, 256, 64, 128, torch.float16),
        (3, 192, 64, 65, torch.float32),
    ]:
        cache = torch.randn(64, bs, 1, width, dtype=dtype, device=device)
        num_blocks = (max_kv + bs - 1) // bs + 1
        bt = torch.randint(0, 64, (B, num_blocks), dtype=torch.int32, device=device)
        kvl = torch.randint(0, max_kv + 1, (B,), dtype=torch.int32, device=device)
        kvl[0] = max_kv
        if B > 1:
            kvl[-1] = 0
        assert supports_triton_gather_index_history(cache, bt, kvl, B, max_kv)
        got = triton_gather_index_history(cache, bt, kvl, B, max_kv)
        ref = _ref_gather_index_history(cache, bt, kvl, B, max_kv)
        assert torch.equal(got, ref), f"Bit-exact mismatch for {(B, max_kv, bs, width, dtype)}"
