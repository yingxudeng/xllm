# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fused Ascend Triton helpers for SFA-DCP decode LSE packing and prefill KV gather.

1. ``triton_pack_dcp_output_max_sum`` fuses ``softmax_max + torch.log(softmax_sum)``
   and 4-element IEEE-754 LSE bit-packing directly into the packed AllToAll send
   buffer (exact wire format consumed by ``fused_dcp_lse_combine``), eliminating
   two FP32 intermediate kernels and allocations across all 61 MLA layers.
2. ``triton_dcp_gather_pack_kv_rope`` fuses two ``index_select`` calls and
   ``torch.cat([kv_nope, key_rope], dim=-1)`` into one 48-core pass for long-
   context prefill (>=35M output elements), halving HBM traffic and dropping
   both multi-MB intermediate block buffers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from xllm.python.model_executor.forward_context import in_acl_graph

_NPU_NUM_VECTOR_CORES = 48
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Under NPUGraph capture, T=1 (128 rows) has small row count per core; enable
# unconditionally in eager and for >=256 rows in graph for zero regression.
_GRAPH_PACK_MIN_ROWS = 256
# Long-context prefill threshold (~60K+ tokens at bs=128, D=576) where fused
# KV+RoPE gather+pack beats 2x aclnnIndexSelect + aclnnCat.
_KV_GATHER_PACK_MIN_ELEMS = 35_000_000


@triton.jit
def _encode_lse_fp32_to_4(lse):
    bits = lse.to(tl.int32, bitcast=True)
    biased_exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    is_finite = biased_exp != 0xFF
    is_normal = (biased_exp > 0) & is_finite
    sig = tl.where(is_normal, (1 << 23) | frac, 0)
    exp_mag = tl.where(is_normal, biased_exp + 1, 128).to(tl.float32)
    exp_code = tl.where((bits < 0) & is_normal, -exp_mag, exp_mag)
    exp_code = tl.where(is_finite, exp_code, 0.0)
    sig_hi = ((sig >> 16) & 0xFF).to(tl.float32)
    sig_mid = ((sig >> 8) & 0xFF).to(tl.float32)
    sig_lo = (sig & 0xFF).to(tl.float32)
    return exp_code, sig_hi, sig_mid, sig_lo


@triton.jit(
    do_not_specialize=[
        "output_stride_t",
        "output_stride_h",
        "ms_stride_t",
        "ms_stride_h",
        "send_stride_rank",
        "send_stride_scatter",
        "send_stride_replicated",
        "local_scatter_size",
        "num_heads",
        "total_rows",
    ]
)
def _pack_dcp_output_max_sum_kernel(
    output_ptr,
    max_ptr,
    sum_ptr,
    send_ptr,
    output_stride_t,
    output_stride_h,
    ms_stride_t,
    ms_stride_h,
    send_stride_rank,
    send_stride_scatter,
    send_stride_replicated,
    local_scatter_size,
    head_dim: tl.constexpr,
    num_heads,
    total_rows,
    LSE_PACK_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    d_offsets = tl.arange(0, BLOCK_D)
    d_mask = d_offsets < head_dim

    rows_per_core = (total_rows + nprogs - 1) // nprogs
    start_row = pid * rows_per_core
    end_row = tl.minimum(start_row + rows_per_core, total_rows)

    for linear_idx in range(start_row, end_row):
        token_idx = (linear_idx // num_heads).to(tl.int64)
        head_idx = (linear_idx % num_heads).to(tl.int64)
        rank_idx = head_idx // local_scatter_size
        scatter_idx = head_idx % local_scatter_size
        send_base = rank_idx * send_stride_rank + scatter_idx * send_stride_scatter + token_idx * send_stride_replicated

        output = tl.load(
            output_ptr + token_idx * output_stride_t + head_idx * output_stride_h + d_offsets,
            mask=d_mask,
            other=0.0,
        )
        tl.store(send_ptr + send_base + d_offsets, output, mask=d_mask)

        ms_off = token_idx * ms_stride_t + head_idx * ms_stride_h
        smax = tl.load(max_ptr + ms_off).to(tl.float32)
        ssum = tl.load(sum_ptr + ms_off).to(tl.float32)
        lse = smax + tl.log(ssum)

        if LSE_PACK_DIM == 1:
            tl.store(send_ptr + send_base + head_dim, lse.to(send_ptr.dtype.element_ty))
        else:
            exp_code, sig_hi, sig_mid, sig_lo = _encode_lse_fp32_to_4(lse)
            tl.store(send_ptr + send_base + head_dim, exp_code.to(send_ptr.dtype.element_ty))
            tl.store(send_ptr + send_base + head_dim + 1, sig_hi.to(send_ptr.dtype.element_ty))
            tl.store(send_ptr + send_base + head_dim + 2, sig_mid.to(send_ptr.dtype.element_ty))
            tl.store(send_ptr + send_base + head_dim + 3, sig_lo.to(send_ptr.dtype.element_ty))


def _normalize_2d_stats(stat: torch.Tensor, num_tokens: int, num_heads: int) -> torch.Tensor | None:
    if stat.ndim == 3 and stat.shape == (num_tokens, num_heads, 1):
        view = stat.view(num_tokens, num_heads)
    elif stat.ndim == 2 and stat.shape == (num_tokens, num_heads):
        view = stat
    elif stat.ndim == 2 and stat.shape == (num_heads, num_tokens):
        view = stat.transpose(0, 1)
    else:
        return None
    return view


def triton_pack_dcp_output_max_sum(
    sfa_output: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    dcp_size: int,
    send: torch.Tensor,
    *,
    force: bool = False,
) -> bool:
    """Fuse ``softmax_max + log(softmax_sum)`` into the packed head-scatter A2A send buffer."""
    device = sfa_output.device
    if (
        device.type != "npu"
        or softmax_max.device != device
        or softmax_sum.device != device
        or send.device != device
        or sfa_output.ndim != 3
        or send.ndim != 4
        or sfa_output.dtype not in _SUPPORTED_DTYPES
        or send.dtype != sfa_output.dtype
        or sfa_output.stride(-1) != 1
        or send.stride(-1) != 1
    ):
        return False

    num_tokens, num_heads, head_dim = (int(x) for x in sfa_output.shape)
    if num_tokens <= 0 or num_heads <= 0 or dcp_size <= 0 or num_heads % dcp_size != 0 or head_dim > 1024:
        return False
    total_rows = num_tokens * num_heads
    if not force and in_acl_graph() and total_rows < _GRAPH_PACK_MIN_ROWS:
        return False

    lse_pack_dim = 1 if sfa_output.dtype == torch.float32 else 4
    local_heads = num_heads // dcp_size
    if tuple(send.shape) != (dcp_size, local_heads, num_tokens, head_dim + lse_pack_dim):
        return False

    smax_2d = _normalize_2d_stats(softmax_max, num_tokens, num_heads)
    ssum_2d = _normalize_2d_stats(softmax_sum, num_tokens, num_heads)
    if smax_2d is None or ssum_2d is None or smax_2d.stride() != ssum_2d.stride():
        return False

    block_d = 1 << (head_dim - 1).bit_length()
    grid = (min(_NPU_NUM_VECTOR_CORES, total_rows),)
    _pack_dcp_output_max_sum_kernel[grid](
        sfa_output,
        smax_2d,
        ssum_2d,
        send,
        sfa_output.stride(0),
        sfa_output.stride(1),
        smax_2d.stride(0),
        smax_2d.stride(1),
        send.stride(0),
        send.stride(1),
        send.stride(2),
        local_heads,
        head_dim,
        num_heads,
        total_rows,
        LSE_PACK_DIM=lse_pack_dim,
        BLOCK_D=block_d,
    )
    return True


@triton.jit(do_not_specialize=["num_valid", "rows_per_block", "nope_dim", "rope_dim"])
def _dcp_gather_pack_kv_rope_kernel(
    nope_ptr,
    rope_ptr,
    ids_ptr,
    out_ptr,
    num_valid,
    rows_per_block,
    nope_dim,
    rope_dim,
    ROWS: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    tiles_per_blk = tl.cdiv(rows_per_block, ROWS)
    total_tiles = num_valid * tiles_per_blk
    r_offs = tl.arange(0, ROWS)
    n_offs = tl.arange(0, BLOCK_NOPE)
    p_offs = tl.arange(0, BLOCK_ROPE)
    n_mask = n_offs < nope_dim
    p_mask = p_offs < rope_dim
    rpb64 = rows_per_block.to(tl.int64)
    nd64 = nope_dim.to(tl.int64)
    rd64 = rope_dim.to(tl.int64)
    od64 = (nope_dim + rope_dim).to(tl.int64)

    task = pid
    while task < total_tiles:
        blk_i = task // tiles_per_blk
        r_tile = task - blk_i * tiles_per_blk
        src_blk = tl.load(ids_ptr + blk_i).to(tl.int64)
        row = r_tile * ROWS + r_offs
        r_valid = row < rows_per_block
        row64 = row.to(tl.int64)
        n_val = tl.load(
            nope_ptr + (src_blk * rpb64 + row64)[:, None] * nd64 + n_offs[None, :],
            mask=r_valid[:, None] & n_mask[None, :],
            other=0,
        )
        p_val = tl.load(
            rope_ptr + (src_blk * rpb64 + row64)[:, None] * rd64 + p_offs[None, :],
            mask=r_valid[:, None] & p_mask[None, :],
            other=0,
        )
        dst_base = (blk_i.to(tl.int64) * rpb64 + row64)[:, None] * od64
        tl.store(out_ptr + dst_base + n_offs[None, :], n_val, mask=r_valid[:, None] & n_mask[None, :])
        tl.store(out_ptr + dst_base + nd64 + p_offs[None, :], p_val, mask=r_valid[:, None] & p_mask[None, :])
        task += nprogs


def triton_dcp_gather_pack_kv_rope(
    kv_nope: torch.Tensor,
    key_rope: torch.Tensor,
    valid_block_ids: torch.Tensor,
    *,
    force: bool = False,
) -> torch.Tensor | None:
    """Fuse ``index_select(kv_nope)``, ``index_select(key_rope)``, and ``cat(..., -1)``."""
    device = kv_nope.device
    if (
        device.type != "npu"
        or key_rope.device != device
        or valid_block_ids.device != device
        or kv_nope.ndim < 2
        or kv_nope.shape[:-1] != key_rope.shape[:-1]
        or kv_nope.dtype != key_rope.dtype
        or kv_nope.dtype not in (torch.bfloat16, torch.float16)
        or not kv_nope.is_contiguous()
        or not key_rope.is_contiguous()
        or valid_block_ids.ndim != 1
        or valid_block_ids.dtype not in (torch.int32, torch.int64)
    ):
        return None
    num_valid = valid_block_ids.numel()
    nope_dim = kv_nope.shape[-1]
    rope_dim = key_rope.shape[-1]
    if num_valid == 0 or nope_dim <= 0 or rope_dim <= 0 or nope_dim > 512 or rope_dim > 128:
        return None
    rows_per_block = kv_nope[0].numel() // nope_dim
    out_elems = num_valid * rows_per_block * (nope_dim + rope_dim)
    if not force and out_elems < _KV_GATHER_PACK_MIN_ELEMS:
        return None

    out = torch.empty((num_valid, *kv_nope.shape[1:-1], nope_dim + rope_dim), dtype=kv_nope.dtype, device=device)
    rows = 32 if rows_per_block >= 32 else 16
    block_nope = max(16, 1 << (nope_dim - 1).bit_length())
    block_rope = max(16, 1 << (rope_dim - 1).bit_length())
    tiles = num_valid * ((rows_per_block + rows - 1) // rows)
    grid = (min(_NPU_NUM_VECTOR_CORES, tiles),)
    _dcp_gather_pack_kv_rope_kernel[grid](
        kv_nope,
        key_rope,
        valid_block_ids.contiguous(),
        out,
        num_valid,
        rows_per_block,
        nope_dim,
        rope_dim,
        ROWS=rows,
        BLOCK_NOPE=block_nope,
        BLOCK_ROPE=block_rope,
    )
    return out
