# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Wan FP32 LayerNorm and fused modulation with original BF16 rounding."""

import torch
import triton
import triton.language as tl

from xllm_kernel.ops.normalization._triton._validation import _validate_hidden, _validate_modulation

_NUM_VECTOR_CORES = 48


@triton.jit(do_not_specialize=["scale_batch_stride", "shift_batch_stride", "tokens"])
def _modulation_kernel(
    normalized: tl.tensor,
    output: tl.tensor,
    scale: tl.tensor,
    shift: tl.tensor,
    scale_batch_stride: tl.tensor,
    shift_batch_stride: tl.tensor,
    tokens: tl.tensor,
    width: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    batch = tl.program_id(1).to(tl.int64)
    column = tl.arange(0, block_size)
    valid = column < width
    # Hoist broadcast modulation parameters once per VectorCore across all assigned tokens.
    one_plus_scale = 1.0 + tl.load(scale + batch * scale_batch_stride + column, valid, 0)
    shifts = tl.load(shift + batch * shift_batch_stride + column, valid, 0)
    base_offset = batch * tokens.to(tl.int64) * width

    tokens_per_prog = (tokens + num_progs - 1) // num_progs
    t_start = pid * tokens_per_prog
    t_end = tl.minimum(t_start + tokens_per_prog, tokens)
    for token in range(t_start, t_end):
        row_offset = base_offset + token.to(tl.int64) * width + column
        values = tl.load(normalized + row_offset, valid, 0)
        result = values * one_plus_scale + shifts
        tl.store(
            output + row_offset,
            result.to(tl.bfloat16, fp_downcast_rounding="rtne"),
            valid,
        )


def wan_layer_norm_modulation(
    hidden: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float
) -> torch.Tensor:
    _validate_hidden(hidden)
    _validate_modulation(hidden, scale)
    _validate_modulation(hidden, shift)
    batch, tokens, width = hidden.shape
    # Keep CANN's FP32 reduction and normalization rounding. A different
    # reduction order crosses BF16 midpoints and changes Wan's denoising path.
    normalized = torch.nn.functional.layer_norm(hidden.float(), (width,), eps=eps)
    output = torch.empty(hidden.shape, device=hidden.device, dtype=hidden.dtype)
    cores_per_batch = max(1, _NUM_VECTOR_CORES // batch)
    _modulation_kernel[(min(cores_per_batch, tokens), batch)](
        normalized,
        output,
        scale,
        shift,
        scale.stride(0),
        shift.stride(0),
        tokens,
        width,
        triton.next_power_of_2(width),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return output
