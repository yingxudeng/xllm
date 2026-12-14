"""Fused kPool read_pools Triton kernel for GLM-5.3-Flash on Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48


@triton.jit
def _kpool_read_pools_kernel(
    cache_ptr,
    bt_ptr,
    kv_lens_ptr,
    out_k_ptr,
    out_i_ptr,
    out_v_ptr,
    batch_size,
    num_pools,
    pool_bs,
    max_blocks,
    bt_stride_b,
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

    for task in range(pid, total_pools, num_progs):
        b = task // num_pools
        p = task - b * num_pools
        kv_len = tl.load(kv_lens_ptr + b).to(tl.int64)
        blk_idx = tl.minimum(p // pool_bs, max_blocks - 1)
        phys_blk = tl.maximum(tl.load(bt_ptr + b * bt_stride_b + blk_idx).to(tl.int64), 0)
        slot = phys_blk * pool_bs + (p % pool_bs)
        k_row = tl.load(cache_ptr + slot * HEAD_DIM + d_offs)
        tl.store(out_k_ptr + b * out_k_stride_b + p * out_k_stride_p + d_offs, k_row)

        member = p * RATE + r_offs
        idx = tl.where(member < kv_len, member, -1)
        tl.store(out_i_ptr + b * out_i_stride_b + p * out_i_stride_p + r_offs, idx)
        valid = (p + 1) * RATE <= kv_len
        tl.store(out_v_ptr + b * out_v_stride_b + p, valid)


def supports_triton_kpool_read_pools(
    pool_cache: torch.Tensor,
    block_table: torch.Tensor,
    kv_lens: torch.Tensor,
    n_pools: int,
    rate: int,
) -> bool:
    """Return True when inputs match the fused NPU Triton kPool read_pools contract."""
    if pool_cache.device.type != "npu" or n_pools <= 0 or block_table.shape[0] <= 0 or block_table.shape[1] <= 0:
        return False
    if block_table.device != pool_cache.device or kv_lens.device != pool_cache.device:
        return False
    if not pool_cache.is_contiguous() or block_table.ndim != 2 or block_table.stride(-1) != 1:
        return False
    if rate <= 0 or rate > 16 or (rate & (rate - 1)) != 0:
        return False
    head_dim = pool_cache.shape[-1]
    if head_dim <= 0 or head_dim > 256 or (head_dim & (head_dim - 1)) != 0:
        return False
    return pool_cache.dtype in (torch.bfloat16, torch.float16, torch.float32)


def triton_kpool_read_pools(
    pool_cache: torch.Tensor,
    block_table: torch.Tensor,
    kv_lens: torch.Tensor,
    n_pools: int,
    rate: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read paged compressed kPool keys, indices, and validity masks in one NPU Triton pass."""
    pool_bs = pool_cache.shape[1]
    head_dim = pool_cache.shape[-1]
    batch_size = block_table.shape[0]
    device = pool_cache.device
    pool_flat = pool_cache.reshape(-1, head_dim)
    kv_flat = kv_lens.reshape(-1).contiguous()
    pool_keys = torch.empty((batch_size, n_pools, head_dim), dtype=pool_cache.dtype, device=device)
    pool_indices = torch.empty((batch_size, n_pools, rate), dtype=torch.long, device=device)
    pool_valid = torch.empty((batch_size, n_pools), dtype=torch.bool, device=device)

    grid = (min(_NUM_VECTOR_CORES, batch_size * n_pools),)
    _kpool_read_pools_kernel[grid](
        pool_flat,
        block_table,
        kv_flat,
        pool_keys,
        pool_indices,
        pool_valid,
        batch_size,
        n_pools,
        pool_bs,
        block_table.shape[1],
        block_table.stride(0),
        pool_keys.stride(0),
        pool_keys.stride(1),
        pool_indices.stride(0),
        pool_indices.stride(1),
        pool_valid.stride(0),
        RATE=rate,
        HEAD_DIM=head_dim,
    )
    return pool_keys, pool_indices, pool_valid
