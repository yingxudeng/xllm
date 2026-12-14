"""Ascend NPU Triton kernels for Qwen3.5 / Qwen3.5-VL 3-axis mRoPE cos/sin gathering."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_DEFAULT_NUM_CORES = 48


@triton.jit
def _build_mrope_cos_sin_1d_kernel(
    cache_ptr,
    pos_ptr,
    out_ptr,
    num_tokens,
    cache_stride_p,
    out_stride_t,
    ROTARY_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    d_offs = tl.arange(0, ROTARY_DIM)
    t_offs = tl.arange(0, BLOCK_T)
    num_tiles = tl.cdiv(num_tokens, BLOCK_T)

    for tile in range(pid, num_tiles, num_progs):
        ts = tile * BLOCK_T + t_offs
        tm = ts < num_tokens
        ps = tl.load(pos_ptr + ts, mask=tm, other=0).to(tl.int64)
        vals = tl.load(cache_ptr + ps[:, None] * cache_stride_p + d_offs[None, :], mask=tm[:, None])
        base = out_ptr + ts[:, None] * out_stride_t
        tl.store(base + d_offs[None, :], vals, mask=tm[:, None])
        tl.store(base + ROTARY_DIM + d_offs[None, :], vals, mask=tm[:, None])
        tl.store(base + 2 * ROTARY_DIM + d_offs[None, :], vals, mask=tm[:, None])


@triton.jit
def _build_mrope_cos_sin_2d_kernel(
    cache_ptr,
    pos_ptr,
    out_ptr,
    num_tokens,
    cache_stride_p,
    pos_stride_a,
    pos_stride_t,
    out_stride_t,
    ROTARY_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    d_offs = tl.arange(0, ROTARY_DIM)
    t_offs = tl.arange(0, BLOCK_T)
    num_tiles = tl.cdiv(num_tokens, BLOCK_T)

    for tile in range(pid, num_tiles, num_progs):
        ts = tile * BLOCK_T + t_offs
        tm = ts < num_tokens
        base = out_ptr + ts[:, None] * out_stride_t
        for axis in tl.static_range(0, 3):
            ps = tl.load(pos_ptr + axis * pos_stride_a + ts * pos_stride_t, mask=tm, other=0).to(tl.int64)
            vals = tl.load(cache_ptr + ps[:, None] * cache_stride_p + d_offs[None, :], mask=tm[:, None])
            tl.store(base + axis * ROTARY_DIM + d_offs[None, :], vals, mask=tm[:, None])


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def supports_triton_build_mrope_cos_sin(
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    in_graph: bool,
) -> bool:
    """Return whether the fused Ascend Triton mRoPE gather kernel is supported and beneficial."""
    if not in_graph:
        return False
    if cos_sin_cache.device.type != "npu" or positions.device != cos_sin_cache.device:
        return False
    if cos_sin_cache.ndim != 2 or cos_sin_cache.stride(-1) != 1:
        return False
    rotary_dim = cos_sin_cache.shape[1]
    if not _is_power_of_two(rotary_dim) or rotary_dim > 256:
        return False
    if positions.ndim == 1:
        return positions.numel() >= 16 and positions.is_contiguous()
    if positions.ndim == 2:
        # Gate 2D VLM positions to T >= 2 where eliminating transpose + contiguous
        # copy yields 1.88x-3.84x speedup without T=1 launch overhead.
        return positions.shape[0] == 3 and positions.shape[1] >= 2
    return False


def triton_build_mrope_cos_sin(
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Gather three-axis cosine/sine rows into ``[rows, 3 * rotary_dim]`` in one kernel."""
    rows = positions.shape[-1]
    rotary_dim = cos_sin_cache.shape[1]
    out = cos_sin_cache.new_empty((rows, 3 * rotary_dim))
    if rows <= 48:
        block_t = 1
    elif rows <= 1024:
        block_t = 16
    else:
        block_t = 64
    grid = (min(_DEFAULT_NUM_CORES, (rows + block_t - 1) // block_t),)
    if positions.ndim == 1:
        _build_mrope_cos_sin_1d_kernel[grid](
            cos_sin_cache,
            positions,
            out,
            rows,
            cos_sin_cache.stride(0),
            out.stride(0),
            ROTARY_DIM=rotary_dim,
            BLOCK_T=block_t,
        )
    else:
        _build_mrope_cos_sin_2d_kernel[grid](
            cos_sin_cache,
            positions,
            out,
            rows,
            cos_sin_cache.stride(0),
            positions.stride(0),
            positions.stride(1),
            out.stride(0),
            ROTARY_DIM=rotary_dim,
            BLOCK_T=block_t,
        )
    return out
