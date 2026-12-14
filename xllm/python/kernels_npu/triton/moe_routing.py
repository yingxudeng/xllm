"""Fused Triton MoE routing activation kernels for Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48


@triton.jit
def _softplus_sqrt_bias_kernel(
    logits_ptr,
    bias_ptr,
    sel_ptr,
    scores_ptr,
    rows,
    cols,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    c_offs = tl.arange(0, BLOCK_C)
    mask = c_offs < cols
    bias = tl.load(bias_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)

    for r in range(pid, rows, num_progs):
        offs = r * cols + c_offs
        x = tl.load(logits_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        # Matches PyTorch F.softplus(x, beta=1, threshold=20).sqrt().
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))
        scores = tl.sqrt(sp)
        tl.store(scores_ptr + offs, scores, mask=mask)
        tl.store(sel_ptr + offs, scores + bias, mask=mask)


def softplus_sqrt_bias_triton(
    router_logits: torch.Tensor,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (scores + bias, scores) where scores = softplus(router_logits).sqrt()."""
    logits_c = router_logits.contiguous()
    bias_c = bias.contiguous()
    rows, cols = logits_c.shape
    sel = torch.empty_like(logits_c, dtype=torch.float32)
    scores = torch.empty_like(logits_c, dtype=torch.float32)
    if rows == 0 or cols == 0:
        return sel, scores
    block_c = triton.next_power_of_2(cols)
    grid = (min(_NUM_VECTOR_CORES, rows),)
    _softplus_sqrt_bias_kernel[grid](logits_c, bias_c, sel, scores, rows, cols, BLOCK_C=block_c)
    return sel, scores
