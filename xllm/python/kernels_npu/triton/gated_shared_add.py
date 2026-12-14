"""Ascend NPU Triton kernel for fused routed + shared * sigmoid(gate) addition."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_DEFAULT_NUM_CORES = 48
_BLOCK_D = 2048
_GRAPH_MIN_TOKENS = 2
_GRAPH_MAX_TOKENS = 512


@triton.jit
def _gated_shared_add_kernel(
    routed_ptr,
    shared_ptr,
    gate_ptr,
    out_ptr,
    num_tokens,
    hidden_size,
    r_stride_t,
    s_stride_t,
    g_stride_t,
    o_stride_t,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    d_offs = tl.arange(0, BLOCK_D)
    num_d_tiles = tl.cdiv(hidden_size, BLOCK_D)
    total_tasks = num_tokens * num_d_tiles

    for task in range(pid, total_tasks, num_progs):
        t = task // num_d_tiles
        tile = task - t * num_d_tiles
        d0 = tile * BLOCK_D
        offs = d0 + d_offs
        mask = offs < hidden_size

        gate_val = tl.load(gate_ptr + t * g_stride_t).to(tl.float32)
        scale = tl.sigmoid(gate_val)
        r = tl.load(routed_ptr + t * r_stride_t + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(shared_ptr + t * s_stride_t + offs, mask=mask, other=0.0).to(tl.float32)
        y = r + s * scale
        tl.store(out_ptr + t * o_stride_t + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def supports_triton_gated_shared_add(
    routed: torch.Tensor,
    shared: torch.Tensor,
    gate_logit: torch.Tensor,
    *,
    in_graph: bool,
) -> bool:
    """Return whether the fused Ascend Triton kernel is faster and supported."""
    if routed.device.type != "npu" or shared.device != routed.device or gate_logit.device != routed.device:
        return False
    if routed.dtype not in (torch.bfloat16, torch.float16) or shared.dtype != routed.dtype:
        return False
    if routed.ndim != 2 or shared.shape != routed.shape:
        return False
    if gate_logit.ndim != 2 or gate_logit.shape != (routed.shape[0], 1):
        return False
    if routed.stride(-1) != 1 or shared.stride(-1) != 1:
        return False
    if routed.numel() == 0:
        return False
    # Gate strictly to ACLGraph multi-token decode/verify buckets [2, 512]
    # where fusing sigmoid + mul + add eliminates 2 extra kernel launches with
    # zero regression at T=1 or large HBM-bound prefill shapes.
    return in_graph and _GRAPH_MIN_TOKENS <= routed.shape[0] <= _GRAPH_MAX_TOKENS


def triton_gated_shared_add(
    routed: torch.Tensor,
    shared: torch.Tensor,
    gate_logit: torch.Tensor,
) -> torch.Tensor:
    """Compute ``routed + shared * sigmoid(gate_logit)`` in one fused NPU kernel."""
    num_tokens, hidden_size = routed.shape
    out = torch.empty_like(routed)
    num_d_tiles = (hidden_size + _BLOCK_D - 1) // _BLOCK_D
    grid = (min(_DEFAULT_NUM_CORES, num_tokens * num_d_tiles),)
    _gated_shared_add_kernel[grid](
        routed,
        shared,
        gate_logit,
        out,
        num_tokens,
        hidden_size,
        routed.stride(0),
        shared.stride(0),
        gate_logit.stride(0),
        out.stride(0),
        BLOCK_D=_BLOCK_D,
    )
    return out
