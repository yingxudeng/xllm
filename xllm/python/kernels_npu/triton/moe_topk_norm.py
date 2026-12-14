"""Ascend NPU Triton kernel for fused MoE top-k weight gather, normalization, scaling, and int32 index cast."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_DEFAULT_NUM_CORES = 48
_GRAPH_MAX_TOKENS = 1024


@triton.jit
def _moe_topk_gather_norm_kernel(
    scores_ptr,
    idx_ptr,
    weights_ptr,
    idx_i32_ptr,
    num_tokens,
    routed_scaling,
    s_stride_t,
    i_stride_t,
    w_stride_t,
    oi_stride_t,
    NORM_TOPK: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    k_offs = tl.arange(0, TOPK)
    t_offs = tl.arange(0, BLOCK_T)
    num_tiles = tl.cdiv(num_tokens, BLOCK_T)

    for tile in range(pid, num_tiles, num_progs):
        ts = tile * BLOCK_T + t_offs
        tm = ts < num_tokens
        idx = tl.load(idx_ptr + ts[:, None] * i_stride_t + k_offs[None, :], mask=tm[:, None], other=0).to(tl.int64)
        tl.store(idx_i32_ptr + ts[:, None] * oi_stride_t + k_offs[None, :], idx.to(tl.int32), mask=tm[:, None])
        w = tl.load(scores_ptr + ts[:, None] * s_stride_t + idx, mask=tm[:, None], other=0.0).to(tl.float32)
        if NORM_TOPK:
            denom = tl.sum(w, axis=1)[:, None] + 1e-20
            w = w / denom
        w = w * routed_scaling
        tl.store(weights_ptr + ts[:, None] * w_stride_t + k_offs[None, :], w, mask=tm[:, None])


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def supports_triton_moe_topk_gather_norm(
    scores: torch.Tensor,
    indices: torch.Tensor,
    *,
    in_graph: bool,
) -> bool:
    """Return whether the fused Ascend Triton kernel is supported and beneficial."""
    if not in_graph:
        return False
    if scores.device.type != "npu" or indices.device != scores.device:
        return False
    if scores.ndim != 2 or indices.ndim != 2:
        return False
    if scores.shape[0] != indices.shape[0] or not (0 < scores.shape[0] <= _GRAPH_MAX_TOKENS):
        return False
    if scores.dtype != torch.float32 or scores.stride(-1) != 1 or indices.stride(-1) != 1:
        return False
    return _is_power_of_two(indices.shape[1]) and indices.shape[1] <= 32


def triton_moe_topk_gather_norm(
    scores: torch.Tensor,
    indices: torch.Tensor,
    routed_scaling: float,
    *,
    norm_topk_prob: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather top-k scores, normalize, scale, and cast expert indices to int32 in one kernel."""
    num_tokens, topk = indices.shape
    weights = torch.empty((num_tokens, topk), dtype=torch.float32, device=scores.device)
    indices_i32 = torch.empty((num_tokens, topk), dtype=torch.int32, device=scores.device)
    if num_tokens <= 48:
        block_t = 1
    elif num_tokens <= 384:
        block_t = 8
    else:
        block_t = 32
    grid = (min(_DEFAULT_NUM_CORES, (num_tokens + block_t - 1) // block_t),)
    _moe_topk_gather_norm_kernel[grid](
        scores,
        indices,
        weights,
        indices_i32,
        num_tokens,
        float(routed_scaling),
        scores.stride(0),
        indices.stride(0),
        weights.stride(0),
        indices_i32.stride(0),
        NORM_TOPK=norm_topk_prob and topk > 1,
        TOPK=topk,
        BLOCK_T=block_t,
    )
    return weights, indices_i32
