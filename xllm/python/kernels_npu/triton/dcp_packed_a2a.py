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
"""DCP packed AllToAll: pack output+LSE into one HCCL payload, then fused LSE combine.

Source: vllm-ascend ``vllm_ascend/ops/triton/sfa_cp.py`` (PR 14457).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .utils import get_vectorcore_num


@triton.jit
def _encode_lse_fp32_to_4(lse):
    """Decompose FP32 LSE into exact (exponent_code, sig_hi, sig_mid, sig_lo) via IEEE-754 bits."""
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


@triton.jit
def _decode_lse_4_to_fp32(exp_code, sig_hi, sig_mid, sig_lo):
    """Reconstruct FP32 LSE from 4 packed elements via integer bit assembly."""
    packed_valid = exp_code != 0.0
    is_neg = exp_code < 0.0
    exp_mag = tl.where(is_neg, -exp_code, exp_code).to(tl.int32)
    sig_int = (sig_hi.to(tl.int32) << 16) | (sig_mid.to(tl.int32) << 8) | sig_lo.to(tl.int32)
    nonzero = sig_int != 0
    biased_exp = tl.maximum(exp_mag - 1, 0) & 0xFF
    sign_bit = tl.where(is_neg, -2147483648, 0).to(tl.int32)
    bits = tl.where(nonzero, sign_bit | (biased_exp << 23) | (sig_int & 0x7FFFFF), 0)
    lse = bits.to(tl.float32, bitcast=True)
    valid_lse = packed_valid & (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
    return lse, valid_lse


@triton.jit(
    do_not_specialize=[
        "output_stride_t",
        "output_stride_h",
        "lse_stride_t",
        "lse_stride_h",
        "send_stride_rank",
        "send_stride_scatter",
        "send_stride_replicated",
        "local_scatter_size",
        "num_heads",
        "total_rows",
    ]
)
def _pack_dcp_output_lse_kernel(
    output_ptr,
    lse_ptr,
    send_ptr,
    output_stride_t,
    output_stride_h,
    output_stride_d,
    lse_stride_t,
    lse_stride_h,
    send_stride_rank,
    send_stride_scatter,
    send_stride_replicated,
    send_stride_d,
    local_scatter_size,
    head_dim: tl.constexpr,
    num_heads,
    total_rows,
    SCATTER_TOKENS: tl.constexpr,
    LSE_PACK_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    UNIT_STRIDE: tl.constexpr,
):
    program_idx = tl.program_id(0)
    num_programs = tl.num_programs(0)
    d_offsets = tl.arange(0, BLOCK_D)
    d_mask = d_offsets < head_dim
    rows_per_prog = (total_rows + num_programs - 1) // num_programs
    row_start = program_idx * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, total_rows)

    for linear_idx in range(row_start, row_end):
        token_idx = (linear_idx // num_heads).to(tl.int64)
        head_idx = (linear_idx % num_heads).to(tl.int64)

        if SCATTER_TOKENS:
            rank_idx = token_idx // local_scatter_size
            scatter_idx = token_idx % local_scatter_size
            replicated_idx = head_idx
        else:
            rank_idx = head_idx // local_scatter_size
            scatter_idx = head_idx % local_scatter_size
            replicated_idx = token_idx

        send_base = (
            rank_idx * send_stride_rank + scatter_idx * send_stride_scatter + replicated_idx * send_stride_replicated
        )
        in_base = token_idx * output_stride_t + head_idx * output_stride_h
        if UNIT_STRIDE:
            output = tl.load(output_ptr + in_base + d_offsets, mask=d_mask, other=0.0)
            tl.store(send_ptr + send_base + d_offsets, output, mask=d_mask)
        else:
            output = tl.load(output_ptr + in_base + d_offsets * output_stride_d, mask=d_mask, other=0.0)
            tl.store(send_ptr + send_base + d_offsets * send_stride_d, output, mask=d_mask)

        lse = tl.load(lse_ptr + token_idx * lse_stride_t + head_idx * lse_stride_h).to(tl.float32)
        if LSE_PACK_DIM == 1:
            tl.store(
                send_ptr + send_base + head_dim * send_stride_d,
                lse.to(send_ptr.dtype.element_ty),
            )
        else:
            exp_code, sig_hi, sig_mid, sig_lo = _encode_lse_fp32_to_4(lse)
            tl.store(send_ptr + send_base + head_dim * send_stride_d, exp_code.to(send_ptr.dtype.element_ty))
            tl.store(send_ptr + send_base + (head_dim + 1) * send_stride_d, sig_hi.to(send_ptr.dtype.element_ty))
            tl.store(send_ptr + send_base + (head_dim + 2) * send_stride_d, sig_mid.to(send_ptr.dtype.element_ty))
            tl.store(send_ptr + send_base + (head_dim + 3) * send_stride_d, sig_lo.to(send_ptr.dtype.element_ty))


@triton.jit
def _load_packed_lse(recv_ptr, recv_base, recv_stride_d, head_dim: tl.constexpr, LSE_PACK_DIM: tl.constexpr):
    if LSE_PACK_DIM == 1:
        lse = tl.load(recv_ptr + recv_base + head_dim * recv_stride_d).to(tl.float32)
        valid_lse = (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
        return lse, valid_lse
    exp_code = tl.load(recv_ptr + recv_base + head_dim * recv_stride_d).to(tl.float32)
    sig_hi = tl.load(recv_ptr + recv_base + (head_dim + 1) * recv_stride_d).to(tl.float32)
    sig_mid = tl.load(recv_ptr + recv_base + (head_dim + 2) * recv_stride_d).to(tl.float32)
    sig_lo = tl.load(recv_ptr + recv_base + (head_dim + 3) * recv_stride_d).to(tl.float32)
    return _decode_lse_4_to_fp32(exp_code, sig_hi, sig_mid, sig_lo)


@triton.jit(
    do_not_specialize=[
        "recv_stride_rank",
        "recv_stride_scatter",
        "recv_stride_replicated",
        "local_output_stride_t",
        "local_output_stride_h",
        "local_lse_stride_t",
        "local_lse_stride_h",
        "output_stride_t",
        "output_stride_h",
        "num_heads",
        "total_rows",
    ]
)
def _fused_dcp_lse_combine_kernel(
    recv_ptr,
    output_ptr,
    local_output_ptr,
    local_lse_ptr,
    recv_stride_rank,
    recv_stride_scatter,
    recv_stride_replicated,
    recv_stride_d,
    local_output_stride_t,
    local_output_stride_h,
    local_output_stride_d,
    local_lse_stride_t,
    local_lse_stride_h,
    output_stride_t,
    output_stride_h,
    output_stride_d,
    head_dim: tl.constexpr,
    num_heads,
    total_rows,
    DCP_SIZE: tl.constexpr,
    SCATTER_TOKENS: tl.constexpr,
    LSE_PACK_DIM: tl.constexpr,
    HAS_LOCAL: tl.constexpr,
    BLOCK_D: tl.constexpr,
    UNIT_STRIDE: tl.constexpr,
):
    program_idx = tl.program_id(0)
    num_programs = tl.num_programs(0)
    d_offsets = tl.arange(0, BLOCK_D)
    d_mask = d_offsets < head_dim
    rows_per_prog = (total_rows + num_programs - 1) // num_programs
    row_start = program_idx * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, total_rows)

    for linear_idx in range(row_start, row_end):
        token_idx = (linear_idx // num_heads).to(tl.int64)
        head_idx = (linear_idx % num_heads).to(tl.int64)

        if SCATTER_TOKENS:
            scatter_idx = token_idx
            replicated_idx = head_idx
        else:
            scatter_idx = head_idx
            replicated_idx = token_idx

        lse_max = -float("inf")
        weight_sum = 0.0
        merged = tl.zeros([BLOCK_D], dtype=tl.float32)

        if HAS_LOCAL:
            local_lse_value = tl.load(
                local_lse_ptr + token_idx * local_lse_stride_t + head_idx * local_lse_stride_h
            ).to(tl.float32)
            local_valid = (
                (local_lse_value == local_lse_value)
                & (local_lse_value != float("inf"))
                & (local_lse_value != -float("inf"))
            )
            local_base = token_idx * local_output_stride_t + head_idx * local_output_stride_h
            if UNIT_STRIDE:
                local_out = tl.load(local_output_ptr + local_base + d_offsets, mask=d_mask, other=0.0).to(tl.float32)
            else:
                local_out = tl.load(
                    local_output_ptr + local_base + d_offsets * local_output_stride_d, mask=d_mask, other=0.0
                ).to(tl.float32)
            lse_max = tl.where(local_valid, local_lse_value, -float("inf"))
            weight_sum = tl.where(local_valid, 1.0, 0.0)
            merged = tl.where(local_valid, local_out, 0.0)

        # Single-pass online LSE merge: decode each rank's packed LSE once.
        base_sr = scatter_idx * recv_stride_scatter + replicated_idx * recv_stride_replicated
        for rank_idx in tl.static_range(DCP_SIZE):
            recv_base = rank_idx * recv_stride_rank + base_sr
            lse, valid_lse = _load_packed_lse(recv_ptr, recv_base, recv_stride_d, head_dim, LSE_PACK_DIM)
            if UNIT_STRIDE:
                partial_output = tl.load(recv_ptr + recv_base + d_offsets, mask=d_mask, other=0.0).to(tl.float32)
            else:
                partial_output = tl.load(recv_ptr + recv_base + d_offsets * recv_stride_d, mask=d_mask, other=0.0).to(
                    tl.float32
                )
            cand_max = tl.where(valid_lse, tl.maximum(lse_max, lse), lse_max)
            scale_old = tl.where(
                valid_lse & (lse_max != -float("inf")),
                tl.exp(lse_max - cand_max),
                tl.where(valid_lse, 0.0, 1.0),
            )
            scale_cur = tl.where(valid_lse, tl.exp(lse - cand_max), 0.0)
            merged = merged * scale_old + partial_output * scale_cur
            weight_sum = weight_sum * scale_old + scale_cur
            lse_max = cand_max

        inv_denom = 1.0 / tl.where(weight_sum > 0.0, weight_sum, 1.0)
        merged = merged * inv_denom
        out_base = token_idx * output_stride_t + head_idx * output_stride_h
        if UNIT_STRIDE:
            tl.store(output_ptr + out_base + d_offsets, merged, mask=d_mask)
        else:
            tl.store(output_ptr + out_base + d_offsets * output_stride_d, merged, mask=d_mask)


@triton.jit(
    do_not_specialize=[
        "recv_stride_rank",
        "recv_stride_scatter",
        "recv_stride_replicated",
        "output_stride_t",
        "output_stride_h",
        "num_heads",
        "total_rows",
    ]
)
def _fused_dcp_lse_combine_tiled_kernel(
    recv_ptr,
    output_ptr,
    recv_stride_rank,
    recv_stride_scatter,
    recv_stride_replicated,
    output_stride_t,
    output_stride_h,
    head_dim: tl.constexpr,
    num_heads,
    total_rows,
    DCP_SIZE: tl.constexpr,
    SCATTER_TOKENS: tl.constexpr,
    LSE_PACK_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROW_TILE: tl.constexpr,
):
    program_idx = tl.program_id(0)
    num_programs = tl.num_programs(0)
    d_offsets = tl.arange(0, BLOCK_D)[None, :]
    d_mask = d_offsets < head_dim
    r_offsets = tl.arange(0, ROW_TILE)

    total_tiles = (total_rows + ROW_TILE - 1) // ROW_TILE
    tiles_per_prog = (total_tiles + num_programs - 1) // num_programs
    tile_start = program_idx * tiles_per_prog
    tile_end = tl.minimum(tile_start + tiles_per_prog, total_tiles)

    for tile in range(tile_start, tile_end):
        lin = tile * ROW_TILE + r_offsets
        rmask = lin < total_rows
        token_idx = (lin // num_heads).to(tl.int64)
        head_idx = (lin % num_heads).to(tl.int64)
        if SCATTER_TOKENS:
            scatter_idx = token_idx
            replicated_idx = head_idx
        else:
            scatter_idx = head_idx
            replicated_idx = token_idx

        lse_max = tl.full((ROW_TILE,), -float("inf"), dtype=tl.float32)
        weight_sum = tl.zeros((ROW_TILE,), dtype=tl.float32)
        merged = tl.zeros((ROW_TILE, BLOCK_D), dtype=tl.float32)
        base_sr = scatter_idx * recv_stride_scatter + replicated_idx * recv_stride_replicated

        for rank_idx in tl.static_range(DCP_SIZE):
            recv_base = rank_idx * recv_stride_rank + base_sr
            if LSE_PACK_DIM == 1:
                lse = tl.load(recv_ptr + recv_base + head_dim, mask=rmask, other=0.0).to(tl.float32)
                valid_lse = rmask & (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
            else:
                exp_c = tl.load(recv_ptr + recv_base + head_dim, mask=rmask, other=0.0).to(tl.float32)
                s_hi = tl.load(recv_ptr + recv_base + (head_dim + 1), mask=rmask, other=0.0).to(tl.float32)
                s_mid = tl.load(recv_ptr + recv_base + (head_dim + 2), mask=rmask, other=0.0).to(tl.float32)
                s_lo = tl.load(recv_ptr + recv_base + (head_dim + 3), mask=rmask, other=0.0).to(tl.float32)
                lse, valid_lse = _decode_lse_4_to_fp32(exp_c, s_hi, s_mid, s_lo)
                valid_lse = rmask & valid_lse

            partial = tl.load(recv_ptr + recv_base[:, None] + d_offsets, mask=rmask[:, None] & d_mask, other=0.0).to(
                tl.float32
            )
            cand_max = tl.where(valid_lse, tl.maximum(lse_max, lse), lse_max)
            scale_old = tl.where(
                valid_lse & (lse_max != -float("inf")),
                tl.exp(lse_max - cand_max),
                tl.where(valid_lse, 0.0, 1.0),
            )
            scale_cur = tl.where(valid_lse, tl.exp(lse - cand_max), 0.0)
            merged = merged * scale_old[:, None] + partial * scale_cur[:, None]
            weight_sum = weight_sum * scale_old + scale_cur
            lse_max = cand_max

        inv_denom = 1.0 / tl.where(weight_sum > 0.0, weight_sum, 1.0)
        merged = merged * inv_denom[:, None]
        out_base = token_idx * output_stride_t + head_idx * output_stride_h
        tl.store(output_ptr + out_base[:, None] + d_offsets, merged, mask=rmask[:, None] & d_mask)


def _lse_pack_dim(output_dtype: torch.dtype) -> int:
    if output_dtype in (torch.bfloat16, torch.float16):
        return 4
    if output_dtype == torch.float32:
        return 1
    raise TypeError(f"DCP packed A2A supports bfloat16, float16, or float32 output, got {output_dtype}.")


def packed_send_shape(
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    dcp_size: int,
    scatter_dim: int,
    dtype: torch.dtype,
) -> tuple[int, int, int, int]:
    local_scatter_size = (num_tokens if scatter_dim == 0 else num_heads) // dcp_size
    replicated_size = num_heads if scatter_dim == 0 else num_tokens
    return (dcp_size, local_scatter_size, replicated_size, head_dim + _lse_pack_dim(dtype))


def _lse_token_head_strides(softmax_lse: torch.Tensor, num_tokens: int, num_heads: int) -> tuple[int, int]:
    if softmax_lse.ndim == 2:
        if tuple(softmax_lse.shape) != (num_tokens, num_heads):
            raise RuntimeError(
                f"DCP packed A2A expects LSE [tokens, heads] matching output, got {tuple(softmax_lse.shape)}"
            )
        return int(softmax_lse.stride(0)), int(softmax_lse.stride(1))
    if softmax_lse.shape != (num_tokens, num_heads, 1):
        raise RuntimeError(
            f"DCP packed A2A expects LSE [tokens, heads, 1] matching output, got {tuple(softmax_lse.shape)}"
        )
    return int(softmax_lse.stride(0)), int(softmax_lse.stride(1))


def _validate_dcp_packed_a2a_inputs(
    output: torch.Tensor,
    softmax_lse: torch.Tensor,
    dcp_size: int,
    scatter_dim: int,
) -> tuple[int, int, int, int, int]:
    if output.ndim != 3:
        raise RuntimeError(f"DCP packed A2A expects output [tokens, heads, head_dim], got {tuple(output.shape)}.")
    if softmax_lse.dtype != torch.float32:
        raise TypeError(f"DCP packed A2A requires float32 LSE, got {softmax_lse.dtype}.")
    if output.device != softmax_lse.device:
        raise RuntimeError(
            f"DCP packed A2A requires output and LSE on the same device, got {output.device} and {softmax_lse.device}."
        )
    if output.device.type != "npu":
        raise RuntimeError(f"DCP packed A2A requires an NPU tensor, got {output.device}.")
    if not isinstance(dcp_size, int) or isinstance(dcp_size, bool) or dcp_size <= 0:
        raise ValueError(f"DCP packed A2A requires a positive integer dcp_size, got {dcp_size}.")
    if scatter_dim not in (0, 1):
        raise ValueError(f"DCP packed A2A scatter_dim must be 0 or 1, got {scatter_dim}.")

    num_tokens, num_heads, head_dim = (int(x) for x in output.shape)
    if num_tokens <= 0 or num_heads <= 0 or head_dim <= 0:
        raise RuntimeError(f"DCP packed A2A requires non-empty dimensions, got {tuple(output.shape)}.")
    scatter_size = int(output.shape[scatter_dim])
    if scatter_size % dcp_size != 0:
        raise RuntimeError(
            "DCP packed A2A requires the scatter dimension to be divisible "
            f"by dcp_size, got shape={tuple(output.shape)}, "
            f"scatter_dim={scatter_dim}, and dcp_size={dcp_size}."
        )
    local_scatter_size = scatter_size // dcp_size
    replicated_size = num_heads if scatter_dim == 0 else num_tokens
    return num_tokens, num_heads, head_dim, local_scatter_size, replicated_size


def _grid_size(total_rows: int) -> int:
    vector_cores = get_vectorcore_num()
    if vector_cores <= 0:
        return max(total_rows, 1)
    return min(max(total_rows, 1), vector_cores)


def pack_dcp_output_lse(
    output: torch.Tensor,
    softmax_lse: torch.Tensor,
    dcp_size: int,
    scatter_dim: int,
    send: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack per-rank output and float32 LSE into one contiguous AllToAll payload."""
    num_tokens, num_heads, head_dim, local_scatter_size, replicated_size = _validate_dcp_packed_a2a_inputs(
        output,
        softmax_lse,
        dcp_size,
        scatter_dim,
    )
    lse_stride_t, lse_stride_h = _lse_token_head_strides(softmax_lse, num_tokens, num_heads)
    lse_pack_dim = _lse_pack_dim(output.dtype)
    expected = (dcp_size, local_scatter_size, replicated_size, head_dim + lse_pack_dim)
    if send is None:
        send = torch.empty(expected, dtype=output.dtype, device=output.device)
    elif tuple(send.shape) != expected or send.dtype != output.dtype or not send.is_contiguous():
        raise RuntimeError(
            f"DCP packed A2A send buffer must be contiguous {expected} {output.dtype}, "
            f"got {tuple(send.shape)} {send.dtype} contiguous={send.is_contiguous()}."
        )
    total_rows = num_tokens * num_heads
    unit_stride = output.stride(2) == 1 and send.stride(3) == 1
    _pack_dcp_output_lse_kernel[(_grid_size(total_rows),)](
        output,
        softmax_lse,
        send,
        *output.stride(),
        lse_stride_t,
        lse_stride_h,
        *send.stride(),
        local_scatter_size,
        head_dim,
        num_heads,
        total_rows,
        SCATTER_TOKENS=scatter_dim == 0,
        LSE_PACK_DIM=lse_pack_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        UNIT_STRIDE=unit_stride,
    )
    return send


def fused_dcp_lse_combine(
    recv: torch.Tensor,
    head_dim: int,
    scatter_dim: int,
    output: torch.Tensor | None = None,
    *,
    local_output: torch.Tensor | None = None,
    local_lse: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpack one HCCL payload and merge rank outputs using their LSE.

    An optional local attention contribution is merged in the same kernel pass.
    """
    if recv.ndim != 4:
        raise RuntimeError(f"DCP packed A2A combine expects a 4D receive buffer, got {tuple(recv.shape)}.")
    if not recv.is_contiguous():
        raise RuntimeError("DCP packed A2A combine requires a contiguous HCCL receive buffer.")
    if recv.device.type != "npu":
        raise RuntimeError(f"DCP packed A2A combine requires an NPU tensor, got {recv.device}.")
    if scatter_dim not in (0, 1):
        raise ValueError(f"DCP packed A2A combine scatter_dim must be 0 or 1, got {scatter_dim}.")
    if not isinstance(head_dim, int) or isinstance(head_dim, bool) or head_dim <= 0:
        raise ValueError(f"DCP packed A2A combine requires a positive integer head_dim, got {head_dim}.")
    if (local_output is None) != (local_lse is None):
        raise ValueError("DCP packed A2A combine requires local_output and local_lse together.")

    dcp_size, local_scatter_size, replicated_size, packed_dim = (int(x) for x in recv.shape)
    lse_pack_dim = _lse_pack_dim(recv.dtype)
    if packed_dim != head_dim + lse_pack_dim:
        raise RuntimeError(
            "DCP packed A2A combine received an invalid packed dimension: "
            f"expected {head_dim + lse_pack_dim}, got {packed_dim}."
        )
    num_tokens, num_heads = (
        (local_scatter_size, replicated_size) if scatter_dim == 0 else (replicated_size, local_scatter_size)
    )
    expected = (num_tokens, num_heads, head_dim)
    local_lse_strides = (0, 0)
    if local_output is not None:
        _validate_dcp_packed_a2a_inputs(local_output, local_lse, dcp_size=1, scatter_dim=scatter_dim)
        local_lse_strides = _lse_token_head_strides(local_lse, num_tokens, num_heads)
        if tuple(local_output.shape) != expected:
            raise RuntimeError(f"DCP packed A2A local_output must match {expected}, got {tuple(local_output.shape)}.")
        if local_output.dtype != recv.dtype:
            raise RuntimeError(
                f"DCP packed A2A local_output dtype must match recv {recv.dtype}, got {local_output.dtype}."
            )
        if local_output.device != recv.device:
            raise RuntimeError(f"DCP packed A2A local_output must be on {recv.device}, got {local_output.device}.")

    if output is None:
        output = torch.empty(expected, dtype=recv.dtype, device=recv.device)
    elif tuple(output.shape) != expected or output.dtype != recv.dtype or output.device != recv.device:
        raise RuntimeError(
            f"DCP packed A2A output buffer must match {expected} {recv.dtype} on {recv.device}, "
            f"got {tuple(output.shape)} {output.dtype} on {output.device}."
        )

    total_rows = num_tokens * num_heads
    block_d = triton.next_power_of_2(head_dim)
    has_local = local_output is not None
    unit_stride = recv.stride(3) == 1 and output.stride(2) == 1 and (not has_local or local_output.stride(2) == 1)
    # Use vectorized multi-row tiling on large batches where it measurably beats row-by-row.
    if not has_local and unit_stride and total_rows >= 1024:
        row_tile = 8 if block_d <= 256 else 4
        total_tiles = triton.cdiv(total_rows, row_tile)
        _fused_dcp_lse_combine_tiled_kernel[(_grid_size(total_tiles),)](
            recv,
            output,
            recv.stride(0),
            recv.stride(1),
            recv.stride(2),
            output.stride(0),
            output.stride(1),
            head_dim,
            num_heads,
            total_rows,
            DCP_SIZE=dcp_size,
            SCATTER_TOKENS=scatter_dim == 0,
            LSE_PACK_DIM=lse_pack_dim,
            BLOCK_D=block_d,
            ROW_TILE=row_tile,
        )
        return output

    local_out_arg = local_output if has_local else output
    local_lse_arg = local_lse if has_local else output
    local_out_strides = local_output.stride() if has_local else (0, 0, 1)
    _fused_dcp_lse_combine_kernel[(_grid_size(total_rows),)](
        recv,
        output,
        local_out_arg,
        local_lse_arg,
        *recv.stride(),
        *local_out_strides,
        *local_lse_strides,
        *output.stride(),
        head_dim,
        num_heads,
        total_rows,
        DCP_SIZE=dcp_size,
        SCATTER_TOKENS=scatter_dim == 0,
        LSE_PACK_DIM=lse_pack_dim,
        HAS_LOCAL=has_local,
        BLOCK_D=block_d,
        UNIT_STRIDE=unit_stride,
    )
    return output


__all__ = ["fused_dcp_lse_combine", "pack_dcp_output_lse", "packed_send_shape"]
