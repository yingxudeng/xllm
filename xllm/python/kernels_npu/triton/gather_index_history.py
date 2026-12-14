"""Fused paged index-cache history gather Triton kernel for Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48


@triton.jit
def _gather_index_history_kernel(
    cache_ptr,
    bt_ptr,
    kv_lens_ptr,
    out_ptr,
    num_seqs,
    max_kv,
    block_size,
    max_blocks,
    bt_stride_b,
    out_stride_b,
    out_stride_t,
    WIDTH: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_rows = num_seqs * max_kv
    w_offs = tl.arange(0, WIDTH_PAD)
    w_mask = w_offs < WIDTH

    for task in range(pid, total_rows, num_progs):
        b = task // max_kv
        t = task - b * max_kv
        kv_len = tl.load(kv_lens_ptr + b).to(tl.int64)
        out_base = out_ptr + b * out_stride_b + t * out_stride_t
        if t < kv_len:
            blk_idx = tl.minimum(t // block_size, max_blocks - 1)
            phys_blk = tl.maximum(tl.load(bt_ptr + b * bt_stride_b + blk_idx).to(tl.int64), 0)
            slot = phys_blk * block_size + (t % block_size)
            vals = tl.load(cache_ptr + slot * WIDTH + w_offs, mask=w_mask, other=0.0)
            tl.store(out_base + w_offs, vals, mask=w_mask)
        else:
            tl.store(out_base + w_offs, tl.zeros((WIDTH_PAD,), dtype=out_ptr.dtype.element_ty), mask=w_mask)


def supports_triton_gather_index_history(
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    num_seqs: int,
    max_kv: int,
) -> bool:
    """Return True when inputs match the fused NPU Triton index-history gather contract."""
    if index_cache.device.type != "npu" or num_seqs <= 0 or max_kv <= 0 or block_table.shape[1] <= 0:
        return False
    if block_table.device != index_cache.device or kv_seq_lens.device != index_cache.device:
        return False
    if not index_cache.is_contiguous() or block_table.ndim != 2 or block_table.stride(-1) != 1:
        return False
    width = index_cache.shape[-1]
    if width <= 0 or width > 1024:
        return False
    return index_cache.dtype in (torch.bfloat16, torch.float16, torch.float32)


def triton_gather_index_history(
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    num_seqs: int,
    max_kv: int,
) -> torch.Tensor:
    """Gather paged index-cache history and zero out-of-range rows in one NPU Triton pass."""
    block_size = index_cache.shape[1]
    width = index_cache.shape[-1]
    flat = index_cache.reshape(-1, width)
    kv_flat = kv_seq_lens[:num_seqs].reshape(-1).contiguous()
    bt = block_table[:num_seqs]
    out = torch.empty((num_seqs, max_kv, width), dtype=index_cache.dtype, device=index_cache.device)
    grid = (min(_NUM_VECTOR_CORES, num_seqs * max_kv),)
    _gather_index_history_kernel[grid](
        flat,
        bt,
        kv_flat,
        out,
        num_seqs,
        max_kv,
        block_size,
        bt.shape[1],
        bt.stride(0),
        out.stride(0),
        out.stride(1),
        WIDTH=width,
        WIDTH_PAD=triton.next_power_of_2(width),
    )
    return out
