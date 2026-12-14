"""Fused kPool pooled_states Triton kernel for GLM-5.3-Flash on Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48


@triton.jit
def _kpool_pooled_states_kernel(
    packed_ptr,
    first_key_ptr,
    key_valid_ptr,
    ape_ptr,
    pool_keys_ptr,
    pool_indices_ptr,
    pool_valid_ptr,
    batch_size,
    num_tokens,
    num_pools,
    packed_stride_b,
    packed_stride_t,
    kv_stride_b,
    ape_stride_r,
    out_k_stride_b,
    out_k_stride_p,
    out_i_stride_b,
    out_i_stride_p,
    out_v_stride_b,
    RATE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_pools = batch_size * num_pools
    d_offs = tl.arange(0, HEAD_DIM)
    r_offs = tl.arange(0, RATE)

    # Hoist APE table [RATE, HEAD_DIM] into UB once per VectorCore.
    ape = tl.load(ape_ptr + r_offs[:, None] * ape_stride_r + d_offs[None, :]).to(tl.float32)

    for task in range(pid, total_pools, num_progs):
        b = task // num_pools
        p = task - b * num_pools
        fk = tl.load(first_key_ptr + b).to(tl.int64)
        idxs = fk + p * RATE + r_offs
        in_range = idxs < num_tokens
        safe_idxs = tl.minimum(tl.maximum(idxs, 0), num_tokens - 1)
        kv_vals = tl.load(key_valid_ptr + b * kv_stride_b + safe_idxs) != 0
        slot_valid = kv_vals & in_range
        pool_ok = tl.min(slot_valid.to(tl.int32), axis=0) != 0

        stored_idxs = tl.where(slot_valid, idxs, -1)
        tl.store(pool_indices_ptr + b * out_i_stride_b + p * out_i_stride_p + r_offs, stored_idxs)
        tl.store(pool_valid_ptr + b * out_v_stride_b + p, pool_ok)

        row_ptrs = packed_ptr + b * packed_stride_b + safe_idxs[:, None] * packed_stride_t
        keys = tl.load(row_ptrs + d_offs[None, :]).to(tl.float32)
        gates = tl.load(row_ptrs + HEAD_DIM + d_offs[None, :]).to(tl.float32)

        logits = gates + ape
        logits = tl.where(slot_valid[:, None], logits, -float("inf"))
        max_l = tl.max(logits, axis=0)
        safe_max = tl.where(max_l == -float("inf"), 0.0, max_l)
        exps = tl.where(slot_valid[:, None], tl.exp(logits - safe_max[None, :]), 0.0)
        denom = tl.sum(exps, axis=0)
        safe_denom = tl.where(denom > 0.0, denom, 1.0)
        weights = tl.where(denom[None, :] > 0.0, exps / safe_denom[None, :], 0.0)
        weights_dt = weights.to(pool_keys_ptr.dtype.element_ty).to(tl.float32)
        pool_key = tl.sum(weights_dt * keys, axis=0).to(pool_keys_ptr.dtype.element_ty)
        tl.store(pool_keys_ptr + b * out_k_stride_b + p * out_k_stride_p + d_offs, pool_key)


def supports_triton_kpool_pooled_states(
    packed_states: torch.Tensor,
    key_valid: torch.Tensor,
    ape: torch.Tensor,
) -> bool:
    """Return True when inputs match the fused NPU Triton kPool pooled_states contract."""
    if packed_states.device.type != "npu" or packed_states.numel() == 0:
        return False
    if key_valid.device != packed_states.device or ape.device != packed_states.device:
        return False
    if packed_states.ndim != 3 or key_valid.ndim != 2 or ape.ndim != 2:
        return False
    rate, head_dim = ape.shape
    if packed_states.shape[:2] != key_valid.shape or packed_states.size(2) != 2 * head_dim + 1:
        return False
    if rate <= 0 or rate > 16 or (rate & (rate - 1)) != 0:
        return False
    if head_dim <= 0 or head_dim > 256 or (head_dim & (head_dim - 1)) != 0:
        return False
    if packed_states.stride(-1) != 1 or key_valid.stride(-1) != 1 or ape.stride(-1) != 1:
        return False
    return packed_states.dtype in (torch.bfloat16, torch.float16, torch.float32) and key_valid.dtype in (
        torch.bool,
        torch.uint8,
    )


def triton_kpool_pooled_states(
    packed_states: torch.Tensor,
    key_valid: torch.Tensor,
    ape: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute kPool pooled keys, indices, and validity masks in one fused NPU Triton pass."""
    rate, head_dim = ape.shape
    batch_size, total_len = packed_states.shape[:2]
    n_pools = (total_len + rate - 1) // rate
    device = packed_states.device

    first_key = torch.where(
        key_valid.any(-1),
        key_valid.to(torch.int32).argmax(-1),
        torch.full((batch_size,), total_len, dtype=torch.long, device=device),
    )
    pool_keys = torch.empty((batch_size, n_pools, head_dim), dtype=packed_states.dtype, device=device)
    pool_indices = torch.empty((batch_size, n_pools, rate), dtype=torch.long, device=device)
    pool_valid = torch.empty((batch_size, n_pools), dtype=torch.bool, device=device)

    grid = (min(_NUM_VECTOR_CORES, batch_size * n_pools),)
    _kpool_pooled_states_kernel[grid](
        packed_states,
        first_key,
        key_valid,
        ape,
        pool_keys,
        pool_indices,
        pool_valid,
        batch_size,
        total_len,
        n_pools,
        packed_states.stride(0),
        packed_states.stride(1),
        key_valid.stride(0),
        ape.stride(0),
        pool_keys.stride(0),
        pool_keys.stride(1),
        pool_indices.stride(0),
        pool_indices.stride(1),
        pool_valid.stride(0),
        RATE=rate,
        HEAD_DIM=head_dim,
    )
    return pool_keys, pool_indices, pool_valid
