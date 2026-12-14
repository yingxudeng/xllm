"""Ascend NPU Triton kernels for GLM-5.3 compressed kPool cache updates."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl

_DEFAULT_NUM_CORES = 48


@triton.jit
def _kpool_update_phase1_uniform_kernel(
    cache_flat_ptr,
    tail_cache_ptr,
    k_ptr,
    gate_ptr,
    pos_ptr,
    valid_ptr,
    bt_ptr,
    read_ids_ptr,
    ape_ptr,
    num_tokens,
    query_len,
    num_slots,
    tail_capacity,
    cache_flat_rows,
    pool_block_size,
    max_blocks,
    bt_by_req,
    cache_stride_r,
    tail_stride_s,
    tail_stride_c,
    tail_stride_t,
    k_stride_r,
    g_stride_r,
    bt_stride_r,
    ape_stride_m,
    RATE: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    d_offs = tl.arange(0, D)

    for tok in range(pid, num_tokens, num_progs):
        req_idx = tok // query_len
        row_start = req_idx * query_len
        read_id = tl.load(read_ids_ptr + req_idx).to(tl.int64)
        req_pos = tl.load(pos_ptr + tok).to(tl.int64)

        if (read_id > 0) & (req_pos >= RATE - 1) & (((req_pos + 1) % RATE) == 0):
            safe_read_id = tl.minimum(read_id, num_slots - 1)
            req_pos0 = tl.load(pos_ptr + row_start).to(tl.int64)
            all_valid = 1
            for m in tl.static_range(0, RATE):
                mpos = req_pos - RATE + 1 + m
                srow = mpos - req_pos0
                safe_srow = tl.minimum(tl.maximum(srow, 0), query_len - 1)
                spos = tl.load(pos_ptr + row_start + safe_srow).to(tl.int64)
                from_cur = (srow >= 0) & (srow < query_len) & (spos == mpos)
                if from_cur:
                    v = tl.load(valid_ptr + row_start + safe_srow).to(tl.int32)
                    if v == 0:
                        all_valid = 0
                else:
                    trow = mpos % tail_capacity
                    g0 = tl.load(
                        tail_cache_ptr + safe_read_id * tail_stride_s + tail_stride_c + trow * tail_stride_t
                    ).to(tl.float32)
                    is_fin = (g0 < float("inf")) & (g0 > -float("inf"))
                    if not is_fin:
                        all_valid = 0

            if all_valid != 0:
                pool_id = req_pos // RATE
                logical_blk = pool_id // pool_block_size
                if logical_blk < max_blocks:
                    bt_row = req_idx if bt_by_req != 0 else row_start
                    phys_blk = tl.load(bt_ptr + bt_row * bt_stride_r + logical_blk).to(tl.int64)
                    if phys_blk >= 0:
                        max_l = tl.full((D,), -float("inf"), dtype=tl.float32)
                        for m in tl.static_range(0, RATE):
                            mpos = req_pos - RATE + 1 + m
                            srow = mpos - req_pos0
                            safe_srow = tl.minimum(tl.maximum(srow, 0), query_len - 1)
                            spos = tl.load(pos_ptr + row_start + safe_srow).to(tl.int64)
                            from_cur = (srow >= 0) & (srow < query_len) & (spos == mpos)
                            if from_cur:
                                g_m = tl.load(gate_ptr + (row_start + safe_srow) * g_stride_r + d_offs).to(tl.float32)
                            else:
                                trow = mpos % tail_capacity
                                g_m = tl.load(
                                    tail_cache_ptr
                                    + safe_read_id * tail_stride_s
                                    + tail_stride_c
                                    + trow * tail_stride_t
                                    + d_offs
                                ).to(tl.float32)
                            a_m = tl.load(ape_ptr + m * ape_stride_m + d_offs).to(tl.float32)
                            max_l = tl.maximum(max_l, g_m + a_m)

                        denom = tl.zeros((D,), dtype=tl.float32)
                        for m in tl.static_range(0, RATE):
                            mpos = req_pos - RATE + 1 + m
                            srow = mpos - req_pos0
                            safe_srow = tl.minimum(tl.maximum(srow, 0), query_len - 1)
                            spos = tl.load(pos_ptr + row_start + safe_srow).to(tl.int64)
                            from_cur = (srow >= 0) & (srow < query_len) & (spos == mpos)
                            if from_cur:
                                g_m = tl.load(gate_ptr + (row_start + safe_srow) * g_stride_r + d_offs).to(tl.float32)
                            else:
                                trow = mpos % tail_capacity
                                g_m = tl.load(
                                    tail_cache_ptr
                                    + safe_read_id * tail_stride_s
                                    + tail_stride_c
                                    + trow * tail_stride_t
                                    + d_offs
                                ).to(tl.float32)
                            a_m = tl.load(ape_ptr + m * ape_stride_m + d_offs).to(tl.float32)
                            denom += tl.exp(g_m + a_m - max_l)

                        acc = tl.zeros((D,), dtype=tl.float32)
                        for m in tl.static_range(0, RATE):
                            mpos = req_pos - RATE + 1 + m
                            srow = mpos - req_pos0
                            safe_srow = tl.minimum(tl.maximum(srow, 0), query_len - 1)
                            spos = tl.load(pos_ptr + row_start + safe_srow).to(tl.int64)
                            from_cur = (srow >= 0) & (srow < query_len) & (spos == mpos)
                            if from_cur:
                                g_m = tl.load(gate_ptr + (row_start + safe_srow) * g_stride_r + d_offs).to(tl.float32)
                                k_m = tl.load(k_ptr + (row_start + safe_srow) * k_stride_r + d_offs).to(tl.float32)
                            else:
                                trow = mpos % tail_capacity
                                g_m = tl.load(
                                    tail_cache_ptr
                                    + safe_read_id * tail_stride_s
                                    + tail_stride_c
                                    + trow * tail_stride_t
                                    + d_offs
                                ).to(tl.float32)
                                k_m = tl.load(
                                    tail_cache_ptr + safe_read_id * tail_stride_s + trow * tail_stride_t + d_offs
                                ).to(tl.float32)
                            a_m = tl.load(ape_ptr + m * ape_stride_m + d_offs).to(tl.float32)
                            p_m = (tl.exp(g_m + a_m - max_l) / denom).to(k_ptr.dtype.element_ty).to(tl.float32)
                            prod_m = (p_m * k_m).to(k_ptr.dtype.element_ty).to(tl.float32)
                            acc += prod_m

                        slot = tl.minimum(
                            phys_blk * pool_block_size + (pool_id % pool_block_size),
                            cache_flat_rows - 1,
                        )
                        tl.store(
                            cache_flat_ptr + slot * cache_stride_r + d_offs,
                            acc.to(cache_flat_ptr.dtype.element_ty),
                        )


@triton.jit
def _kpool_update_phase2_uniform_kernel(
    tail_cache_ptr,
    src_tail_ptr,
    k_ptr,
    gate_ptr,
    pos_ptr,
    valid_ptr,
    read_ids_ptr,
    write_ids_ptr,
    num_requests,
    query_len,
    num_slots,
    tail_capacity,
    tail_stride_s,
    tail_stride_c,
    tail_stride_t,
    src_stride_b,
    src_stride_c,
    src_stride_t,
    k_stride_r,
    g_stride_r,
    HAS_DISTINCT_IO: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    d_offs = tl.arange(0, D)

    for req_idx in range(pid, num_requests, num_progs):
        write_id = tl.load(write_ids_ptr + req_idx).to(tl.int64)
        if write_id > 0:
            safe_write_id = tl.minimum(write_id, num_slots - 1)
            dst_base = tail_cache_ptr + safe_write_id * tail_stride_s
            if HAS_DISTINCT_IO:
                read_id = tl.load(read_ids_ptr + req_idx).to(tl.int64)
                if read_id > 0:
                    src_base = src_tail_ptr + req_idx * src_stride_b
                    for tc in range(0, tail_capacity):
                        kv = tl.load(src_base + tc * src_stride_t + d_offs)
                        gv = tl.load(src_base + src_stride_c + tc * src_stride_t + d_offs)
                        tl.store(dst_base + tc * tail_stride_t + d_offs, kv)
                        tl.store(dst_base + tail_stride_c + tc * tail_stride_t + d_offs, gv)

            row_start = req_idx * query_len
            row_end = row_start + query_len
            stash_start = tl.maximum(row_start, row_end - tail_capacity)
            for r in range(stash_start, row_end):
                pos = tl.load(pos_ptr + r).to(tl.int64)
                if pos >= 0:
                    trow = pos % tail_capacity
                    v = tl.load(valid_ptr + r).to(tl.int32)
                    if v != 0:
                        kv = tl.load(k_ptr + r * k_stride_r + d_offs).to(tail_cache_ptr.dtype.element_ty)
                        gv = tl.load(gate_ptr + r * g_stride_r + d_offs).to(tail_cache_ptr.dtype.element_ty)
                    else:
                        kv = tl.zeros((D,), dtype=tail_cache_ptr.dtype.element_ty)
                        gv = tl.full((D,), -float("inf"), dtype=tail_cache_ptr.dtype.element_ty)
                    tl.store(dst_base + trow * tail_stride_t + d_offs, kv)
                    tl.store(dst_base + tail_stride_c + trow * tail_stride_t + d_offs, gv)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def supports_triton_update_compressed_kpool(
    flat_k: torch.Tensor,
    flat_gate: torch.Tensor,
    flat_valid: torch.Tensor,
    flat_positions: torch.Tensor,
    compressed_cache: torch.Tensor,
    tail_cache: torch.Tensor,
    flat_tail_read_ids: torch.Tensor,
    flat_tail_write_ids: torch.Tensor,
    block_table: torch.Tensor,
    query_lens: Sequence[int],
    ape: torch.Tensor,
    rate: int,
) -> bool:
    """Return whether the Ascend NPU Triton kPool update kernels support this call."""
    dev = flat_k.device
    if dev.type != "npu":
        return False
    if any(
        t.device != dev
        for t in (
            flat_gate,
            flat_valid,
            flat_positions,
            compressed_cache,
            tail_cache,
            flat_tail_read_ids,
            flat_tail_write_ids,
            block_table,
            ape,
        )
    ):
        return False
    if len(query_lens) == 0:
        return False
    first_len = query_lens[0]
    if first_len <= 0 or any(q != first_len for q in query_lens):
        return False
    head_dim = flat_k.shape[-1]
    if not _is_power_of_two(head_dim) or rate <= 0 or rate > 16:
        return False
    if ape.ndim != 2 or ape.shape != (rate, head_dim):
        return False
    if block_table.ndim != 2 or block_table.shape[1] <= 0:
        return False
    if not compressed_cache.is_contiguous() or not tail_cache.is_contiguous():
        return False
    if flat_k.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    return (
        flat_k.stride(-1) == 1
        and flat_gate.stride(-1) == 1
        and flat_valid.is_contiguous()
        and flat_positions.is_contiguous()
        and flat_tail_read_ids.is_contiguous()
        and flat_tail_write_ids.is_contiguous()
        and block_table.stride(-1) == 1
        and ape.stride(-1) == 1
    )


def triton_update_compressed_kpool(
    flat_k: torch.Tensor,
    flat_gate: torch.Tensor,
    flat_valid: torch.Tensor,
    flat_positions: torch.Tensor,
    compressed_cache: torch.Tensor,
    tail_cache: torch.Tensor,
    flat_tail_read_ids: torch.Tensor,
    flat_tail_write_ids: torch.Tensor,
    block_table: torch.Tensor,
    query_lens: Sequence[int],
    ape: torch.Tensor,
    rate: int,
    *,
    has_distinct_tail_io: bool,
) -> None:
    """Complete compressed kPools (Phase 1) and persist raw tails (Phase 2) via Triton."""
    num_requests = len(query_lens)
    query_len = int(query_lens[0])
    head_dim = flat_k.shape[-1]
    cache_flat = compressed_cache.view(-1, head_dim)
    pool_block_size = compressed_cache.shape[1]
    num_slots = tail_cache.shape[0]
    tail_capacity = tail_cache.shape[2]
    bt_by_req = 1 if block_table.shape[0] == num_requests else 0

    src_tail = None
    if has_distinct_tail_io:
        safe_read_ids = flat_tail_read_ids[:num_requests].to(torch.int64).clamp(0, num_slots - 1)
        src_tail = tail_cache.index_select(0, safe_read_ids)

    total_tokens = num_requests * query_len
    _kpool_update_phase1_uniform_kernel[(min(_DEFAULT_NUM_CORES, total_tokens),)](
        cache_flat,
        tail_cache,
        flat_k,
        flat_gate,
        flat_positions,
        flat_valid,
        block_table,
        flat_tail_read_ids,
        ape,
        total_tokens,
        query_len,
        num_slots,
        tail_capacity,
        cache_flat.shape[0],
        pool_block_size,
        block_table.shape[1],
        bt_by_req,
        cache_flat.stride(0),
        tail_cache.stride(0),
        tail_cache.stride(1),
        tail_cache.stride(2),
        flat_k.stride(0),
        flat_gate.stride(0),
        block_table.stride(0),
        ape.stride(0),
        RATE=rate,
        D=head_dim,
    )

    src_ptr = src_tail if src_tail is not None else tail_cache
    _kpool_update_phase2_uniform_kernel[(min(_DEFAULT_NUM_CORES, num_requests),)](
        tail_cache,
        src_ptr,
        flat_k,
        flat_gate,
        flat_positions,
        flat_valid,
        flat_tail_read_ids,
        flat_tail_write_ids,
        num_requests,
        query_len,
        num_slots,
        tail_capacity,
        tail_cache.stride(0),
        tail_cache.stride(1),
        tail_cache.stride(2),
        src_ptr.stride(0),
        src_ptr.stride(1),
        src_ptr.stride(2),
        flat_k.stride(0),
        flat_gate.stride(0),
        HAS_DISTINCT_IO=has_distinct_tail_io,
        D=head_dim,
    )
