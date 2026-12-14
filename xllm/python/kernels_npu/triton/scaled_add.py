"""Fused FP32-accumulated scaled addition Triton kernel for Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_BLOCK_SIZE = 4096


@triton.jit
def _scaled_add_fp32_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    alpha,
    numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_blocks = tl.cdiv(numel, BLOCK)
    for b in range(pid, num_blocks, num_progs):
        offs = b * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = x + y * alpha
        tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def scaled_add_fp32_triton(x: torch.Tensor, y: torch.Tensor, alpha: float) -> torch.Tensor:
    """Compute (x.float() + y.float() * alpha).to(x.dtype) in a single NPU kernel."""
    x_c = x.contiguous()
    y_c = y.contiguous()
    out = torch.empty_like(x_c)
    numel = x_c.numel()
    if numel == 0:
        return out
    grid = (min(_NUM_VECTOR_CORES, triton.cdiv(numel, _BLOCK_SIZE)),)
    _scaled_add_fp32_kernel[grid](x_c, y_c, out, float(alpha), numel, BLOCK=_BLOCK_SIZE)
    return out
