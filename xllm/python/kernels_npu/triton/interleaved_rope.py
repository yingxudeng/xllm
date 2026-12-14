"""Fused tiled interleaved RoPE Triton kernels for Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_BLOCK_NOPE = 256


@triton.jit
def _interleaved_rope_tiled_kernel(
    x_ptr,
    pos_ptr,
    cache_ptr,
    out_ptr,
    num_tokens,
    num_heads,
    dim,
    half: tl.constexpr,
    INVERSE: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    rot_dim: tl.constexpr = 2 * half
    total_rows = num_tokens * num_heads
    num_blocks = tl.cdiv(total_rows, BLOCK_R)
    r_base = tl.arange(0, BLOCK_R)
    p_offs = tl.arange(0, half)
    d_offs = tl.arange(0, rot_dim)

    for b in range(pid, num_blocks, num_progs):
        rows = b * BLOCK_R + r_base
        r_mask = rows < total_rows
        t = rows // num_heads
        pos = tl.load(pos_ptr + t, mask=r_mask, other=0).to(tl.int64)
        cos = tl.load(
            cache_ptr + pos[:, None] * rot_dim + p_offs[None, :],
            mask=r_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        sin = tl.load(
            cache_ptr + pos[:, None] * rot_dim + half + p_offs[None, :],
            mask=r_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        if INVERSE:
            sin = -sin

        tail_offs = rows[:, None] * dim + d_offs[None, :]
        tail = tl.load(x_ptr + tail_offs, mask=r_mask[:, None], other=0.0).to(tl.float32)
        even, odd = tl.split(tl.reshape(tail, (BLOCK_R, half, 2)))
        rot_even = even * cos - odd * sin
        rot_odd = even * sin + odd * cos
        rot = tl.reshape(tl.join(rot_even, rot_odd), (BLOCK_R, rot_dim)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + tail_offs, rot, mask=r_mask[:, None])


@triton.jit
def _interleaved_rope_tiled_with_nope_kernel(
    x_ptr,
    pos_ptr,
    cache_ptr,
    out_ptr,
    num_tokens,
    num_heads,
    dim,
    nope_dim,
    half: tl.constexpr,
    INVERSE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    rot_dim: tl.constexpr = 2 * half
    total_rows = num_tokens * num_heads
    num_blocks = tl.cdiv(total_rows, BLOCK_R)
    r_base = tl.arange(0, BLOCK_R)
    p_offs = tl.arange(0, half)
    d_offs = tl.arange(0, rot_dim)
    n_base = tl.arange(0, BLOCK_N)

    for b in range(pid, num_blocks, num_progs):
        rows = b * BLOCK_R + r_base
        r_mask = rows < total_rows
        t = rows // num_heads
        pos = tl.load(pos_ptr + t, mask=r_mask, other=0).to(tl.int64)
        cos = tl.load(
            cache_ptr + pos[:, None] * rot_dim + p_offs[None, :],
            mask=r_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        sin = tl.load(
            cache_ptr + pos[:, None] * rot_dim + half + p_offs[None, :],
            mask=r_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        if INVERSE:
            sin = -sin

        for nb in range(0, nope_dim, BLOCK_N):
            no = nb + n_base
            nmask = r_mask[:, None] & (no[None, :] < nope_dim)
            nv = tl.load(x_ptr + rows[:, None] * dim + no[None, :], mask=nmask, other=0.0)
            tl.store(out_ptr + rows[:, None] * dim + no[None, :], nv, mask=nmask)

        tail_offs = rows[:, None] * dim + nope_dim + d_offs[None, :]
        tail = tl.load(x_ptr + tail_offs, mask=r_mask[:, None], other=0.0).to(tl.float32)
        even, odd = tl.split(tl.reshape(tail, (BLOCK_R, half, 2)))
        rot_even = even * cos - odd * sin
        rot_odd = even * sin + odd * cos
        rot = tl.reshape(tl.join(rot_even, rot_odd), (BLOCK_R, rot_dim)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + tail_offs, rot, mask=r_mask[:, None])


def apply_interleaved_rope_triton(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply (optional inverse) interleaved RoPE to the last 2 * half dims in one NPU kernel."""
    x_c = x.contiguous()
    pos_c = positions.reshape(-1).contiguous()
    cache_c = cos_sin_cache.contiguous()
    out = torch.empty_like(x_c)
    if x_c.numel() == 0:
        return out
    num_tokens = x_c.size(0)
    dim = x_c.size(-1)
    num_heads = x_c.numel() // (num_tokens * dim)
    half = cache_c.size(-1) // 2
    nope_dim = dim - 2 * half
    total_rows = num_tokens * num_heads
    block_r = 16 if dim >= 512 else 32
    grid = (min(_NUM_VECTOR_CORES, triton.cdiv(total_rows, block_r)),)
    if nope_dim == 0:
        _interleaved_rope_tiled_kernel[grid](
            x_c,
            pos_c,
            cache_c,
            out,
            num_tokens,
            num_heads,
            dim,
            half=half,
            INVERSE=inverse,
            BLOCK_R=block_r,
        )
    else:
        _interleaved_rope_tiled_with_nope_kernel[grid](
            x_c,
            pos_c,
            cache_c,
            out,
            num_tokens,
            num_heads,
            dim,
            nope_dim,
            half=half,
            INVERSE=inverse,
            BLOCK_R=block_r,
            BLOCK_N=_BLOCK_NOPE,
        )
    return out
