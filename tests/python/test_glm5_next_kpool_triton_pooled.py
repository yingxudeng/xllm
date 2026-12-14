"""Tests for fused Ascend NPU Triton kPool pooled_states."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.models.glm5_next_kpool import _gather_rows, pooled_states


def _ref_pooled_states(
    packed_states: torch.Tensor, key_valid: torch.Tensor, ape: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rate, head_dim = ape.shape
    keys, gate_scores, _ = torch.split(packed_states, [head_dim, head_dim, 1], dim=-1)
    batch_size, total_len = keys.shape[:2]
    device = keys.device
    first_key = torch.where(
        key_valid.any(-1),
        key_valid.to(torch.int32).argmax(-1),
        torch.full((batch_size,), total_len, dtype=torch.long, device=device),
    )
    n_pools = (total_len + rate - 1) // rate
    pool_offsets = torch.arange(n_pools, device=device) * rate
    slot_offsets = torch.arange(rate, device=device)
    pool_indices = first_key[:, None, None] + pool_offsets[None, :, None] + slot_offsets[None, None, :]
    slot_in_range = pool_indices < total_len
    safe_indices = pool_indices.clamp(0, total_len - 1)
    grouped_keys = _gather_rows(keys, safe_indices)
    grouped_gate_scores = _gather_rows(gate_scores, safe_indices)
    slot_valid = (
        key_valid.to(torch.uint8)
        .gather(1, safe_indices.reshape(batch_size, -1))
        .reshape(batch_size, n_pools, rate)
        .to(torch.bool)
        & slot_in_range
    )
    pool_valid = slot_valid.all(-1)
    logits = grouped_gate_scores.float() + ape.float()[None, None]
    logits = logits.masked_fill(~slot_valid[..., None], float("-inf"))
    weights = torch.nan_to_num(logits.softmax(2)).to(grouped_keys.dtype)
    pool_keys = (weights * grouped_keys).sum(2)
    pool_indices = pool_indices.masked_fill(~slot_valid, -1)
    return pool_keys, pool_indices, pool_valid


def test_kpool_pooled_states_cpu() -> None:
    torch.manual_seed(0)
    packed = torch.randn(2, 13, 65, dtype=torch.float32)
    kv = torch.ones(2, 13, dtype=torch.bool)
    kv[0, :2] = False
    kv[1, :] = False  # all-invalid sequence
    ape = torch.randn(4, 32, dtype=torch.float32)
    gk, gi, gv = pooled_states(packed, kv, ape)
    rk, ri, rv = _ref_pooled_states(packed, kv, ape)
    assert torch.allclose(gk, rk, atol=1e-6, rtol=1e-6)
    assert torch.equal(gi, ri) and torch.equal(gv, rv)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_kpool_pooled_states_npu_triton_parity() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(17)
    for B, T, rate, D, dtype in [
        (1, 513, 4, 128, torch.bfloat16),
        (4, 1027, 4, 128, torch.bfloat16),
        (3, 259, 4, 128, torch.float16),
        (2, 67, 8, 64, torch.float32),
        (2, 30, 3, 64, torch.bfloat16),  # non-pow2 rate fallback
    ]:
        packed = torch.randn(B, T, 2 * D + 1, dtype=dtype, device=device) * 0.5
        kv = torch.ones(B, T, dtype=torch.bool, device=device)
        kv[0, :3] = False
        kv[:, -2:] = False
        if B >= 2:
            kv[1, :] = False  # all-False row must produce zero keys & -1 indices without NaNs
        ape = torch.randn(rate, D, dtype=dtype, device=device) * 0.1

        gk, gi, gv = pooled_states(packed, kv, ape)
        rk, ri, rv = _ref_pooled_states(packed, kv, ape)
        assert not torch.isnan(gk).any()
        assert torch.equal(gi, ri), f"pool_indices mismatch for {(B, T, rate, D, dtype)}"
        assert torch.equal(gv, rv), f"pool_valid mismatch for {(B, T, rate, D, dtype)}"
        if dtype == torch.float32:
            assert torch.allclose(gk, rk, atol=1e-5, rtol=1e-5)
        else:
            cos_sim = F.cosine_similarity(gk.float().flatten(), rk.float().flatten(), dim=0).item()
            assert cos_sim >= 0.99995, f"Low cos {cos_sim} for {(B, T, rate, D, dtype)}"
            assert torch.allclose(gk, rk, atol=2e-2, rtol=2e-2)
