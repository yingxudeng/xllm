"""Ascend NPU Triton kernel for fused GLM-5.3-VL clamped SwiGLU on packed gate_up projections."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_DEFAULT_NUM_CORES = 48
_BLOCK_D = 1024
_EAGER_MIN_TOKENS = 512


@triton.jit
def _clamped_swiglu_packed_kernel(
    gu_ptr,
    out_ptr,
    num_tokens,
    inter_dim,
    gu_stride_t,
    out_stride_t,
    limit,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    d_offs = tl.arange(0, BLOCK_D)
    d_tiles = tl.cdiv(inter_dim, BLOCK_D)
    total = num_tokens * d_tiles

    for task in range(pid, total, num_progs):
        t = task // d_tiles
        dt = task - t * d_tiles
        offs = dt * BLOCK_D + d_offs
        mask = offs < inter_dim
        g = tl.load(gu_ptr + t * gu_stride_t + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + t * gu_stride_t + inter_dim + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.minimum(g, limit)
        u = tl.maximum(tl.minimum(u, limit), -limit)
        y = (g * tl.sigmoid(g)) * u
        tl.store(out_ptr + t * out_stride_t + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def supports_triton_vision_clamped_swiglu(gate_up: torch.Tensor, *, in_graph: bool = False) -> bool:
    """Return whether the Ascend NPU Triton clamped SwiGLU kernel supports this tensor."""
    return (
        gate_up.device.type == "npu"
        and gate_up.ndim == 2
        and gate_up.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and gate_up.shape[0] > 0
        and gate_up.shape[1] > 0
        and gate_up.shape[1] % 2 == 0
        and gate_up.stride(-1) == 1
        and (in_graph or gate_up.shape[0] >= _EAGER_MIN_TOKENS)
    )


def triton_vision_clamped_swiglu(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    """Compute ``silu(clamp(gate, max=limit)) * clamp(up, -limit, limit)`` on ``[T, 2*I]``."""
    num_tokens = gate_up.shape[0]
    inter_dim = gate_up.shape[1] // 2
    out = torch.empty((num_tokens, inter_dim), dtype=gate_up.dtype, device=gate_up.device)
    d_tiles = (inter_dim + _BLOCK_D - 1) // _BLOCK_D
    grid = (min(_DEFAULT_NUM_CORES, num_tokens * d_tiles),)
    _clamped_swiglu_packed_kernel[grid](
        gate_up,
        out,
        num_tokens,
        inter_dim,
        gate_up.stride(0),
        out.stride(0),
        float(limit),
        BLOCK_D=_BLOCK_D,
    )
    return out
