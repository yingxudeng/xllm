"""Fused NEOX rotate-half RoPE Triton kernels for Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48


@triton.jit
def _rotary_half_multihead_kernel(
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
    h_blocks = tl.cdiv(num_heads, BLOCK_H)
    total_tasks = num_tokens * h_blocks
    h_base = tl.arange(0, BLOCK_H)
    p_offs = tl.arange(0, half)

    for task in range(pid, total_tasks, num_progs):
        t = task // h_blocks
        hb = task - t * h_blocks
        hs = hb * BLOCK_H + h_base
        h_mask = hs < num_heads

        # Single 1-D vector load per token reused across all heads in the tile.
        cos = tl.load(cos_ptr + t * cos_stride_t + p_offs).to(tl.float32)
        sin = tl.load(sin_ptr + t * sin_stride_t + p_offs).to(tl.float32)

        x_base = x_ptr + t * x_stride_t + hs[:, None] * x_stride_h
        x1 = tl.load(x_base + p_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(x_base + half + p_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)

        o1 = (x1 * cos[None, :] - x2 * sin[None, :]).to(out_ptr.dtype.element_ty)
        o2 = (x2 * cos[None, :] + x1 * sin[None, :]).to(out_ptr.dtype.element_ty)

        out_base = out_ptr + t * out_stride_t + hs[:, None] * out_stride_h
        tl.store(out_base + p_offs[None, :], o1, mask=h_mask[:, None])
        tl.store(out_base + half + p_offs[None, :], o2, mask=h_mask[:, None])


@triton.jit
def _rotary_half_singlehead_kernel(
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
    num_blocks = tl.cdiv(num_tokens, BLOCK_T)
    t_base = tl.arange(0, BLOCK_T)
    p_offs = tl.arange(0, half)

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

        x_base = x_ptr + ts[:, None] * x_stride_t
        x1 = tl.load(x_base + p_offs[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(x_base + half + p_offs[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)

        o1 = (x1 * cos - x2 * sin).to(out_ptr.dtype.element_ty)
        o2 = (x2 * cos + x1 * sin).to(out_ptr.dtype.element_ty)

        out_base = out_ptr + ts[:, None] * out_stride_t
        tl.store(out_base + p_offs[None, :], o1, mask=t_mask[:, None])
        tl.store(out_base + half + p_offs[None, :], o2, mask=t_mask[:, None])


def supports_triton_rotary_half(
    x: torch.Tensor,
    half_cos: torch.Tensor,
    half_sin: torch.Tensor,
) -> bool:
    """Return True when inputs match the fused NPU Triton rotate-half contract."""
    if x.device.type != "npu" or x.ndim != 3 or x.numel() == 0:
        return False
    if half_cos.device != x.device or half_sin.device != x.device:
        return False
    if half_cos.ndim != 2 or half_sin.ndim != 2 or half_cos.shape != half_sin.shape:
        return False
    num_tokens, _, head_dim = x.shape
    half = half_cos.size(-1)
    if half_cos.size(0) != num_tokens or head_dim != 2 * half:
        return False
    if half <= 0 or half > 128 or (half & (half - 1)) != 0:
        return False
    if x.stride(-1) != 1 or half_cos.stride(-1) != 1 or half_sin.stride(-1) != 1:
        return False
    return x.dtype in (torch.bfloat16, torch.float16, torch.float32)


def triton_apply_rotary_half(
    x: torch.Tensor,
    half_cos: torch.Tensor,
    half_sin: torch.Tensor,
) -> torch.Tensor:
    """Apply NEOX rotate-half RoPE in one fused NPU Triton pass (accepts strided views)."""
    num_tokens, num_heads, head_dim = x.shape
    half = half_cos.size(-1)
    out = torch.empty((num_tokens, num_heads, head_dim), dtype=x.dtype, device=x.device)
    if num_heads == 1:
        block_t = 16 if num_tokens <= 64 else 64
        grid = (min(_NUM_VECTOR_CORES, triton.cdiv(num_tokens, block_t)),)
        _rotary_half_singlehead_kernel[grid](
            x,
            half_cos,
            half_sin,
            out,
            num_tokens,
            x.stride(0),
            half_cos.stride(0),
            half_sin.stride(0),
            out.stride(0),
            half=half,
            BLOCK_T=block_t,
        )
        return out

    block_h = min(32, triton.next_power_of_2(num_heads))
    h_blocks = triton.cdiv(num_heads, block_h)
    grid = (min(_NUM_VECTOR_CORES, num_tokens * h_blocks),)
    _rotary_half_multihead_kernel[grid](
        x,
        half_cos,
        half_sin,
        out,
        num_tokens,
        num_heads,
        x.stride(0),
        x.stride(1),
        half_cos.stride(0),
        half_sin.stride(0),
        out.stride(0),
        out.stride(1),
        half=half,
        BLOCK_H=block_h,
    )
    return out
