"""Fused 4-stream hyper-connection collapse + RMSNorm Triton kernel for Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_BLOCK_H = 2048


@triton.jit
def _hc_pre_rms_norm_4stream_kernel(
    x_ptr,
    pre_ptr,
    w_ptr,
    out_ptr,
    num_tokens,
    hidden_size,
    eps,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    h_base = tl.arange(0, BLOCK_H)

    for t in range(pid, num_tokens, num_progs):
        p0 = tl.load(pre_ptr + t * 4 + 0).to(tl.float32)
        p1 = tl.load(pre_ptr + t * 4 + 1).to(tl.float32)
        p2 = tl.load(pre_ptr + t * 4 + 2).to(tl.float32)
        p3 = tl.load(pre_ptr + t * 4 + 3).to(tl.float32)

        row_base = t * 4 * hidden_size
        sum_sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for hb in range(0, hidden_size, BLOCK_H):
            h = hb + h_base
            mask = h < hidden_size
            v0 = tl.load(x_ptr + row_base + 0 * hidden_size + h, mask=mask, other=0.0).to(tl.float32)
            v1 = tl.load(x_ptr + row_base + 1 * hidden_size + h, mask=mask, other=0.0).to(tl.float32)
            v2 = tl.load(x_ptr + row_base + 2 * hidden_size + h, mask=mask, other=0.0).to(tl.float32)
            v3 = tl.load(x_ptr + row_base + 3 * hidden_size + h, mask=mask, other=0.0).to(tl.float32)
            # Match intermediate dtype rounding of separate hc_pre -> RMSNorm.
            collapsed = (p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3).to(out_ptr.dtype.element_ty).to(tl.float32)
            sum_sq += collapsed * collapsed

        inv_rms = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden_size + eps)
        out_base = t * hidden_size
        for hb in range(0, hidden_size, BLOCK_H):
            h = hb + h_base
            mask = h < hidden_size
            v0 = tl.load(x_ptr + row_base + 0 * hidden_size + h, mask=mask, other=0.0).to(tl.float32)
            v1 = tl.load(x_ptr + row_base + 1 * hidden_size + h, mask=mask, other=0.0).to(tl.float32)
            v2 = tl.load(x_ptr + row_base + 2 * hidden_size + h, mask=mask, other=0.0).to(tl.float32)
            v3 = tl.load(x_ptr + row_base + 3 * hidden_size + h, mask=mask, other=0.0).to(tl.float32)
            collapsed = (p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3).to(out_ptr.dtype.element_ty).to(tl.float32)
            weight = tl.load(w_ptr + h, mask=mask, other=0.0).to(tl.float32)
            out = (collapsed * inv_rms * weight).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + out_base + h, out, mask=mask)


def hc_pre_rms_norm_triton(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fuse 4-stream hyper-connection collapse and RMSNorm into one NPU kernel."""
    x_c = x.contiguous()
    pre_c = pre_mix.contiguous()
    w_c = weight.contiguous()
    num_tokens, _, hidden_size = x_c.shape
    out = torch.empty((num_tokens, hidden_size), dtype=x_c.dtype, device=x_c.device)
    if num_tokens == 0:
        return out
    grid = (min(_NUM_VECTOR_CORES, num_tokens),)
    _hc_pre_rms_norm_4stream_kernel[grid](
        x_c,
        pre_c,
        w_c,
        out,
        num_tokens,
        hidden_size,
        float(eps),
        BLOCK_H=_BLOCK_H,
    )
    return out
