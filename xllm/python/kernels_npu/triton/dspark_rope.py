"""Fused interleaved RoPE Triton kernels from pre-gathered half-width cos/sin for Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48


@triton.jit
def _dspark_interleaved_rope_multihead_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    num_tokens,
    num_heads,
    x_stride_t,
    x_stride_h,
    cos_stride_t,
    sin_stride_t,
    out_stride_t,
    out_stride_h,
    half: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    rot_dim: tl.constexpr = 2 * half
    h_blocks = tl.cdiv(num_heads, BLOCK_H)
    total_tasks = num_tokens * h_blocks
    h_base = tl.arange(0, BLOCK_H)
    p_offs = tl.arange(0, half)
    d_offs = tl.arange(0, rot_dim)

    for task in range(pid, total_tasks, num_progs):
        t = task // h_blocks
        hb = task - t * h_blocks
        hs = hb * BLOCK_H + h_base
        h_mask = hs < num_heads

        cos = tl.load(cos_ptr + t * cos_stride_t + p_offs).to(tl.float32)
        sin = tl.load(sin_ptr + t * sin_stride_t + p_offs).to(tl.float32)

        x_base = x_ptr + t * x_stride_t + hs[:, None] * x_stride_h
        x_full = tl.load(x_base + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        even, odd = tl.split(tl.reshape(x_full, (BLOCK_H, half, 2)))
        r_even = even * cos[None, :] - odd * sin[None, :]
        r_odd = odd * cos[None, :] + even * sin[None, :]
        out_full = tl.reshape(tl.join(r_even, r_odd), (BLOCK_H, rot_dim)).to(out_ptr.dtype.element_ty)

        out_base = out_ptr + t * out_stride_t + hs[:, None] * out_stride_h
        tl.store(out_base + d_offs[None, :], out_full, mask=h_mask[:, None])


@triton.jit
def _dspark_interleaved_rope_singlehead_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    num_tokens,
    x_stride_t,
    cos_stride_t,
    sin_stride_t,
    out_stride_t,
    half: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    rot_dim: tl.constexpr = 2 * half
    num_blocks = tl.cdiv(num_tokens, BLOCK_T)
    t_base = tl.arange(0, BLOCK_T)
    p_offs = tl.arange(0, half)
    d_offs = tl.arange(0, rot_dim)

    for b in range(pid, num_blocks, num_progs):
        ts = b * BLOCK_T + t_base
        t_mask = ts < num_tokens
        cos = tl.load(
            cos_ptr + ts[:, None] * cos_stride_t + p_offs[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        sin = tl.load(
            sin_ptr + ts[:, None] * sin_stride_t + p_offs[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        x_full = tl.load(
            x_ptr + ts[:, None] * x_stride_t + d_offs[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        even, odd = tl.split(tl.reshape(x_full, (BLOCK_T, half, 2)))
        r_even = even * cos - odd * sin
        r_odd = odd * cos + even * sin
        out_full = tl.reshape(tl.join(r_even, r_odd), (BLOCK_T, rot_dim)).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + ts[:, None] * out_stride_t + d_offs[None, :],
            out_full,
            mask=t_mask[:, None],
        )


def supports_triton_dspark_interleaved_rope(
    value: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    """Return True when inputs match the fused NPU Triton interleaved RoPE contract."""
    if value.device.type != "npu" or value.ndim != 3 or value.numel() == 0:
        return False
    if cos.device != value.device or sin.device != value.device:
        return False
    if cos.ndim != 2 or sin.ndim != 2 or cos.shape != sin.shape:
        return False
    num_tokens, _, head_dim = value.shape
    half = cos.size(-1)
    if cos.size(0) != num_tokens or head_dim != 2 * half:
        return False
    if half <= 0 or half > 128 or (half & (half - 1)) != 0:
        return False
    if value.stride(-1) != 1 or cos.stride(-1) != 1 or sin.stride(-1) != 1:
        return False
    return value.dtype in (torch.bfloat16, torch.float16, torch.float32)


def triton_dspark_interleaved_rope(
    value: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply interleaved RoPE from pre-gathered half-width cos/sin in one fused Triton pass."""
    num_tokens, num_heads, head_dim = value.shape
    half = cos.size(-1)
    out = torch.empty((num_tokens, num_heads, head_dim), dtype=value.dtype, device=value.device)
    if num_heads == 1:
        block_t = 16 if num_tokens <= 64 else 64
        grid = (min(_NUM_VECTOR_CORES, triton.cdiv(num_tokens, block_t)),)
        _dspark_interleaved_rope_singlehead_kernel[grid](
            value,
            cos,
            sin,
            out,
            num_tokens,
            value.stride(0),
            cos.stride(0),
            sin.stride(0),
            out.stride(0),
            half=half,
            BLOCK_T=block_t,
        )
        return out

    block_h = min(32, triton.next_power_of_2(num_heads))
    h_blocks = triton.cdiv(num_heads, block_h)
    grid = (min(_NUM_VECTOR_CORES, num_tokens * h_blocks),)
    _dspark_interleaved_rope_multihead_kernel[grid](
        value,
        cos,
        sin,
        out,
        num_tokens,
        num_heads,
        value.stride(0),
        value.stride(1),
        cos.stride(0),
        sin.stride(0),
        out.stride(0),
        out.stride(1),
        half=half,
        BLOCK_H=block_h,
    )
    return out
