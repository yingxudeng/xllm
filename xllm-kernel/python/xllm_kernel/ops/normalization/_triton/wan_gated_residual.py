# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Wan gated residual with separate FP32 multiply and add rounding."""

import torch
import triton
import triton.language as tl

from xllm_kernel.ops.normalization._triton._validation import _validate_hidden, _validate_modulation

_NUM_VECTOR_CORES = 48


@triton.jit(
    do_not_specialize=[
        "hidden_batch_stride",
        "hidden_token_stride",
        "branch_batch_stride",
        "branch_token_stride",
        "gate_batch_stride",
        "tokens",
    ]
)
def _gated_residual_kernel(
    hidden: tl.tensor,
    branch: tl.tensor,
    gate: tl.tensor,
    output: tl.tensor,
    hidden_batch_stride: tl.tensor,
    hidden_token_stride: tl.tensor,
    branch_batch_stride: tl.tensor,
    branch_token_stride: tl.tensor,
    gate_batch_stride: tl.tensor,
    tokens: tl.tensor,
    width: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    batch = tl.program_id(1).to(tl.int64)
    column = tl.arange(0, block_size)
    valid = column < width
    # Hoist the broadcast gate once per VectorCore across all assigned tokens.
    gates = tl.load(gate + batch * gate_batch_stride + column, valid, 0)
    h_batch = hidden + batch * hidden_batch_stride
    b_batch = branch + batch * branch_batch_stride
    o_batch = output + batch * tokens.to(tl.int64) * width

    tokens_per_prog = (tokens + num_progs - 1) // num_progs
    t_start = pid * tokens_per_prog
    t_end = tl.minimum(t_start + tokens_per_prog, tokens)
    for token in range(t_start, t_end):
        t64 = token.to(tl.int64)
        values = tl.load(h_batch + t64 * hidden_token_stride + column, valid, 0).to(tl.float32)
        branches = tl.load(b_batch + t64 * branch_token_stride + column, valid, 0).to(tl.float32)
        result = values + branches * gates
        tl.store(
            o_batch + t64 * width + column,
            result.to(tl.bfloat16, fp_downcast_rounding="rtne"),
            valid,
        )


def wan_gated_residual(hidden: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    _validate_hidden(hidden)
    _validate_modulation(hidden, gate)
    if (
        branch.shape != hidden.shape
        or branch.dtype != hidden.dtype
        or branch.device != hidden.device
        or branch.stride(-1) != 1
    ):
        raise ValueError("Wan residual branch must match the hidden shape, dtype, device and unit last stride")
    batch, tokens, width = hidden.shape
    output = torch.empty(hidden.shape, device=hidden.device, dtype=hidden.dtype)
    cores_per_batch = max(1, _NUM_VECTOR_CORES // batch)
    _gated_residual_kernel[(min(cores_per_batch, tokens), batch)](
        hidden,
        branch,
        gate,
        output,
        hidden.stride(0),
        hidden.stride(1),
        branch.stride(0),
        branch.stride(1),
        gate.stride(0),
        tokens,
        width,
        triton.next_power_of_2(width),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return output
