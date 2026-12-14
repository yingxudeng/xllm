"""Ascend NPU Triton kernel for DeepSeek-V4.1 FP8-E4M3 Engram embedding lookup."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_DEFAULT_NUM_CORES = 48
_QUANT_BLOCK = 32


@triton.jit
def _engram_fp8_lookup_kernel(
    cols_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    num_tokens,
    num_cols,
    vocab_start,
    vocab_end,
    cols_stride_t,
    cols_stride_c,
    w_stride_v,
    s_stride_v,
    out_stride_t,
    out_stride_c,
    D: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = num_tokens * num_cols
    g_offs = tl.arange(0, NUM_GROUPS)
    e_offs = tl.arange(0, 32)
    d_offs = tl.arange(0, D)

    for task in range(pid, total, num_progs):
        t = task // num_cols
        c = task - t * num_cols
        col_id = tl.load(cols_ptr + t * cols_stride_t + c * cols_stride_c).to(tl.int64)
        owned = (col_id >= vocab_start) & (col_id < vocab_end)
        out_base = out_ptr + t * out_stride_t + c * out_stride_c
        if owned:
            local_id = col_id - vocab_start
            s_u8 = tl.load(s_ptr + local_id * s_stride_v + g_offs).to(tl.int32)
            s_bits = tl.where(s_u8 == 0, 0x00400000, s_u8 << 23)
            s_f32 = s_bits.to(tl.float32, bitcast=True)
            bits = tl.load(w_ptr + local_id * w_stride_v + g_offs[:, None] * 32 + e_offs[None, :]).to(tl.int32)
            sign = tl.where((bits & 0x80) != 0, -1.0, 1.0)
            mag = bits & 0x7F
            exp = mag >> 3
            mant = (mag & 0x7).to(tl.float32)
            normal = (1.0 + mant * 0.125) * ((exp + 120) << 23).to(tl.float32, bitcast=True)
            subnormal = mant * 0.001953125
            val = tl.where(exp > 0, normal, subnormal)
            val = tl.where(mag == 0x7F, float("nan"), val)
            out_vals = tl.reshape(val * sign * s_f32[:, None], (D,)).to(tl.bfloat16)
            tl.store(out_base + d_offs, out_vals)
        else:
            tl.store(out_base + d_offs, tl.zeros((D,), dtype=tl.bfloat16))


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def supports_triton_engram_fp8_lookup(
    local_cols: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    quant_block: int,
) -> bool:
    """Return whether the Ascend NPU Triton kernel supports this FP8 Engram lookup."""
    if (
        local_cols.device.type != "npu"
        or weight.device != local_cols.device
        or weight_scale.device != local_cols.device
    ):
        return False
    if local_cols.ndim != 2 or weight.ndim != 2 or weight_scale.ndim != 2:
        return False
    if weight.element_size() != 1 or weight_scale.element_size() != 1:
        return False
    if quant_block != _QUANT_BLOCK:
        return False
    dim = weight.shape[1]
    if dim == 0 or dim % _QUANT_BLOCK != 0:
        return False
    num_groups = dim // _QUANT_BLOCK
    return (
        _is_power_of_two(dim)
        and _is_power_of_two(num_groups)
        and weight_scale.shape[1] == num_groups
        and weight.stride(1) == 1
        and weight_scale.stride(1) == 1
    )


def triton_engram_fp8_lookup(
    local_cols: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
) -> torch.Tensor:
    """Fused FP8-E4M3 + UE8M0 Engram embedding lookup with ownership masking."""
    num_tokens, num_cols = local_cols.shape
    dim = weight.shape[1]
    if num_tokens == 0 or num_cols == 0:
        return torch.empty((num_tokens, num_cols, dim), dtype=torch.bfloat16, device=weight.device)
    raw_w = weight if weight.dtype == torch.uint8 else weight.view(torch.uint8)
    raw_s = weight_scale if weight_scale.dtype == torch.uint8 else weight_scale.view(torch.uint8)
    out = torch.empty((num_tokens, num_cols, dim), dtype=torch.bfloat16, device=weight.device)
    grid = (min(_DEFAULT_NUM_CORES, num_tokens * num_cols),)
    _engram_fp8_lookup_kernel[grid](
        local_cols,
        raw_w,
        raw_s,
        out,
        num_tokens,
        num_cols,
        int(vocab_start),
        int(vocab_end),
        local_cols.stride(0),
        local_cols.stride(1),
        raw_w.stride(0),
        raw_s.stride(0),
        out.stride(0),
        out.stride(1),
        D=dim,
        NUM_GROUPS=dim // _QUANT_BLOCK,
    )
    return out
