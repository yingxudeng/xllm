"""Fused BF16/FP16-in/out FP32-compute LayerNorm Triton kernel for Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MIN_FUSED_ROWS = 2048


@triton.jit
def _fp32_layer_norm_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    num_rows,
    hidden_size,
    eps,
    x_stride_r,
    out_stride_r,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < hidden_size
    if HAS_WEIGHT:
        w = tl.load(w_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(b_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    inv_d = 1.0 / hidden_size

    for r in range(pid, num_rows, num_progs):
        x = tl.load(x_ptr + r * x_stride_r + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) * inv_d
        diff = tl.where(d_mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) * inv_d
        rstd = tl.rsqrt(var + eps)
        y = diff * rstd
        if HAS_WEIGHT:
            y = y * w
        if HAS_BIAS:
            y = y + b
        tl.store(out_ptr + r * out_stride_r + d_offs, y.to(out_ptr.dtype.element_ty), mask=d_mask)


def supports_triton_fp32_layer_norm(x: torch.Tensor, norm: torch.nn.Module) -> bool:
    """Return True when a BF16/FP16 LayerNorm benefits from fused FP32-compute NPU Triton."""
    if not isinstance(norm, torch.nn.LayerNorm):
        return False
    if x.device.type != "npu" or x.dtype not in (torch.bfloat16, torch.float16) or x.numel() == 0:
        return False
    if x.stride(-1) != 1:
        return False
    hidden_size = x.size(-1)
    if tuple(norm.normalized_shape) != (hidden_size,) or hidden_size <= 0 or hidden_size > 8192:
        return False
    num_rows = x.numel() // hidden_size
    if num_rows < _MIN_FUSED_ROWS:
        return False
    if norm.weight is not None and (norm.weight.device != x.device or not norm.weight.is_contiguous()):
        return False
    if norm.bias is not None and (norm.bias.device != x.device or not norm.bias.is_contiguous()):
        return False
    return True


def triton_fp32_layer_norm(x: torch.Tensor, norm: torch.nn.LayerNorm) -> torch.Tensor:
    """Compute norm(x.float()).type_as(x) in one NPU Triton pass without FP32 HBM staging."""
    orig_shape = x.shape
    hidden_size = orig_shape[-1]
    flat = x.reshape(-1, hidden_size)
    num_rows = flat.shape[0]
    out = torch.empty_like(flat)
    has_weight = norm.weight is not None
    has_bias = norm.bias is not None
    w_ptr = norm.weight if has_weight else flat
    b_ptr = norm.bias if has_bias else flat
    grid = (min(_NUM_VECTOR_CORES, num_rows),)
    _fp32_layer_norm_kernel[grid](
        flat,
        w_ptr,
        b_ptr,
        out,
        num_rows,
        hidden_size,
        float(norm.eps),
        flat.stride(0),
        out.stride(0),
        HAS_WEIGHT=has_weight,
        HAS_BIAS=has_bias,
        BLOCK_D=triton.next_power_of_2(hidden_size),
    )
    return out.view(orig_shape)
