"""Ascend NPU Triton kernel for DeepSeek-V4.1 block-wise FP8 E4M3 weight dequantization."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_DEFAULT_NUM_CORES = 48
_BLOCK_SIZE = 32


@triton.jit
def _dequant_fp8_block32_kernel(
    w_ptr,
    s_ptr,
    out_ptr,
    out_dim,
    in_dim,
    num_out_blocks,
    num_in_blocks,
    w_stride_r,
    w_stride_c,
    s_stride_r,
    s_stride_c,
    out_stride_r,
    out_stride_c,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_blocks = num_out_blocks * num_in_blocks
    offs = tl.arange(0, 32)

    for blk in range(pid, total_blocks, num_progs):
        br = blk // num_in_blocks
        bc = blk - br * num_in_blocks
        r_offs = br * 32 + offs
        c_offs = bc * 32 + offs
        r_mask = r_offs < out_dim
        c_mask = c_offs < in_dim
        mask = r_mask[:, None] & c_mask[None, :]

        scale = tl.load(s_ptr + br * s_stride_r + bc * s_stride_c).to(tl.float32)
        bits = tl.load(
            w_ptr + r_offs[:, None] * w_stride_r + c_offs[None, :] * w_stride_c,
            mask=mask,
            other=0,
        ).to(tl.int32)

        sign = tl.where((bits & 0x80) != 0, -1.0, 1.0)
        mag = bits & 0x7F
        exp = mag >> 3
        mant = (mag & 0x7).to(tl.float32)
        normal = (1.0 + mant * 0.125) * ((exp + 120) << 23).to(tl.float32, bitcast=True)
        subnormal = mant * 0.001953125
        val = tl.where(exp > 0, normal, subnormal)
        val = tl.where(mag == 0x7F, float("nan"), val)
        out_vals = (val * sign * scale).to(tl.bfloat16)

        tl.store(
            out_ptr + r_offs[:, None] * out_stride_r + c_offs[None, :] * out_stride_c,
            out_vals,
            mask=mask,
        )


def supports_triton_dequant_fp8_block(
    weight_e4m3: torch.Tensor,
    scale_f32: torch.Tensor,
) -> bool:
    """Return whether the Ascend NPU Triton kernel supports these tensors."""
    return (
        weight_e4m3.device.type == "npu"
        and scale_f32.device == weight_e4m3.device
        and weight_e4m3.ndim == 2
        and scale_f32.ndim == 2
        and weight_e4m3.element_size() == 1
        and weight_e4m3.numel() > 0
    )


def triton_dequant_fp8_block(
    weight_e4m3: torch.Tensor,
    scale_f32: torch.Tensor,
) -> torch.Tensor:
    """Dequantize 2-D 32x32 block-scaled FP8 E4M3 weights directly into BF16."""
    out_dim, in_dim = weight_e4m3.shape
    num_out_blocks = (out_dim + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    num_in_blocks = (in_dim + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    raw_w = weight_e4m3 if weight_e4m3.dtype == torch.uint8 else weight_e4m3.view(torch.uint8)
    out = torch.empty((out_dim, in_dim), dtype=torch.bfloat16, device=weight_e4m3.device)
    grid = (min(_DEFAULT_NUM_CORES, num_out_blocks * num_in_blocks),)
    _dequant_fp8_block32_kernel[grid](
        raw_w,
        scale_f32,
        out,
        out_dim,
        in_dim,
        num_out_blocks,
        num_in_blocks,
        raw_w.stride(0),
        raw_w.stride(1),
        scale_f32.stride(0),
        scale_f32.stride(1),
        out.stride(0),
        out.stride(1),
    )
    return out
