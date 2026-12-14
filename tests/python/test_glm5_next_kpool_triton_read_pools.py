"""Tests for fused Ascend NPU Triton kPool read_pools."""

from __future__ import annotations

import pytest
import torch

from xllm.python.models.glm5_next_kpool import read_pools


def _ref_read_pools(
    pool_cache: torch.Tensor, block_table: torch.Tensor, kv_lens: torch.Tensor, n_pools: int, rate: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pool_bs = pool_cache.shape[1]
    head_dim = pool_cache.shape[-1]
    device = pool_cache.device
    batch_size = block_table.shape[0]
    pool_flat = pool_cache.reshape(-1, head_dim)
    offs = torch.arange(n_pools, device=device)
    blk = (offs // pool_bs).clamp(max=block_table.shape[1] - 1)
    pool_slots = block_table[:, blk].clamp(min=0) * pool_bs + offs[None, :] % pool_bs
    pool_keys = pool_flat[pool_slots.reshape(-1)].reshape(batch_size, n_pools, head_dim)
    slot_off = torch.arange(rate, device=device)
    member = offs[:, None] * rate + slot_off[None, :]
    member_b = member[None].expand(batch_size, -1, -1)
    pool_indices = member_b.masked_fill(member_b >= kv_lens.reshape(-1, 1, 1), -1).contiguous()
    pool_valid = (offs[None, :] + 1) * rate <= kv_lens.reshape(-1, 1)
    return pool_keys, pool_indices, pool_valid


def test_kpool_read_pools_cpu() -> None:
    torch.manual_seed(0)
    pool_cache = torch.randn(16, 8, 1, 32, dtype=torch.bfloat16)
    bt = torch.randint(0, 16, (2, 4), dtype=torch.int64)
    kvl = torch.tensor([18, 0], dtype=torch.int64)
    gk, gi, gv = read_pools(pool_cache, bt, kvl, 8, 4)
    rk, ri, rv = _ref_read_pools(pool_cache, bt, kvl, 8, 4)
    assert torch.equal(gk, rk) and torch.equal(gi, ri) and torch.equal(gv, rv)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_kpool_read_pools_npu_triton_bit_exact() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(23)
    for B, P, rate, D, dtype in [
        (1, 256, 4, 128, torch.bfloat16),
        (4, 513, 4, 128, torch.bfloat16),
        (8, 256, 4, 128, torch.float16),
        (2, 64, 8, 64, torch.float32),
        (2, 32, 3, 64, torch.bfloat16),  # non-pow2 rate fallback
    ]:
        pool_cache = torch.randn(128, 32, 1, D, dtype=dtype, device=device)
        bt = torch.randint(-1, 128, (B, (P + 31) // 32 + 1), dtype=torch.int32, device=device)
        kvl = torch.randint(0, P * rate + 1, (B,), dtype=torch.int32, device=device)
        kvl[0] = P * rate - 2
        gk, gi, gv = read_pools(pool_cache, bt, kvl, P, rate)
        rk, ri, rv = _ref_read_pools(pool_cache, bt, kvl, P, rate)
        assert torch.equal(gk, rk), f"pool_keys mismatch for {(B, P, rate, D, dtype)}"
        assert torch.equal(gi, ri), f"pool_indices mismatch for {(B, P, rate, D, dtype)}"
        assert torch.equal(gv, rv), f"pool_valid mismatch for {(B, P, rate, D, dtype)}"
