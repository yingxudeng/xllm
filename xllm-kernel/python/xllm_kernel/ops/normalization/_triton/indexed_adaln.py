# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""910B/A3 token-wise residual and mean-square operations for MiniMax-H3 AdaLN."""

import torch
import triton
import triton.language as tl

_NPU_NUM_VECTOR_CORES = 48
_PERSISTENT_MIN_TOKENS = 1024
_GATED_ROWS4_MIN_TOKENS = 4096


@triton.jit
def round_to_bf16(values: tl.tensor) -> tl.tensor:
    return values.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)


@triton.jit
def _minimax_h3_residual_mean_square_kernel(
    hidden: tl.tensor,
    residual: tl.tensor,
    means: tl.tensor,
    indices: tl.tensor,
    gate: tl.tensor,
    branch: tl.tensor,
    hidden_stride: tl.tensor,
    gate_stride: tl.tensor,
    branch_stride: tl.tensor,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    if gate is not None:
        index = tl.load(indices + row)
    squares = tl.full((2048,), 0, tl.float32)
    for chunk in tl.static_range(3):
        column = chunk * 2048 + tl.arange(0, 2048)
        valid = column < 5376
        values = tl.load(hidden + row * hidden_stride + column, valid, 0).to(tl.float32)
        if gate is not None:
            gates = tl.load(gate + index * gate_stride + column, valid, 0).to(tl.float32)
            branches = tl.load(branch + row * branch_stride + column, valid, 0).to(tl.float32)
            values = round_to_bf16(values + round_to_bf16(gates * branches))
            tl.store(residual + row * 5376 + column, values, valid)
        squares += values * values
    # Match CANN's FP32 reduction order for the supported 910B row shapes.
    lanes = tl.sum(tl.reshape(squares, (32, 64)), axis=0)
    tl.store(means + row, tl.sum(lanes, axis=0) * (1.0 / 5376))


@triton.jit(do_not_specialize=["tokens", "hidden_stride", "gate_stride", "branch_stride"])
def _minimax_h3_residual_mean_square_persistent_kernel(
    hidden: tl.tensor,
    residual: tl.tensor,
    means: tl.tensor,
    indices: tl.tensor,
    gate: tl.tensor,
    branch: tl.tensor,
    tokens: tl.tensor,
    hidden_stride: tl.tensor,
    gate_stride: tl.tensor,
    branch_stride: tl.tensor,
    rows: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    total_tiles = tl.cdiv(tokens, rows)
    row_offs = tl.arange(0, rows)
    column = tl.arange(0, 2048)
    hs64 = hidden_stride.to(tl.int64)
    gs64 = gate_stride.to(tl.int64)
    bs64 = branch_stride.to(tl.int64)

    tile = pid
    while tile < total_tiles:
        row = tile * rows + row_offs
        live = row < tokens
        row64 = row.to(tl.int64)
        if gate is not None:
            index64 = tl.load(indices + row64, mask=live, other=0).to(tl.int64)
        squares = tl.zeros((rows, 2048), dtype=tl.float32)
        for chunk in tl.static_range(3):
            col_off = chunk * 2048
            valid = live[:, None] & (column[None, :] < 5376 - col_off)
            values = tl.load(hidden + row64[:, None] * hs64 + col_off + column[None, :], valid, 0).to(tl.float32)
            if gate is not None:
                gates = tl.load(gate + index64[:, None] * gs64 + col_off + column[None, :], valid, 0).to(tl.float32)
                branches = tl.load(branch + row64[:, None] * bs64 + col_off + column[None, :], valid, 0).to(tl.float32)
                values = round_to_bf16(values + round_to_bf16(gates * branches))
                tl.store(residual + row64[:, None] * 5376 + col_off + column[None, :], values, valid)
            squares += values * values
        # Match CANN's FP32 reduction order for the supported 910B/A3 row shapes.
        lanes = tl.sum(tl.reshape(squares, (rows, 32, 64)), axis=1)
        tl.store(means + row64, tl.sum(lanes, axis=1) * (1.0 / 5376), mask=live)
        tile += nprogs


def minimax_h3_residual_mean_square(
    hidden: torch.Tensor, indices: torch.Tensor, gate: torch.Tensor | None, branch: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = hidden.size(1)
    residual = hidden.new_empty(hidden.shape) if gate is not None else hidden
    means = hidden.new_empty((tokens,), dtype=torch.float32)
    if tokens == 0:
        return residual, means
    gate_stride = gate.stride(0) if gate is not None else 0
    branch_stride = branch.stride(1) if branch is not None else 0
    if tokens < _PERSISTENT_MIN_TOKENS:
        _minimax_h3_residual_mean_square_kernel[(tokens,)](
            hidden,
            residual,
            means,
            indices,
            gate,
            branch,
            hidden.stride(1),
            gate_stride,
            branch_stride,
            num_warps=8,
            enable_fp_fusion=False,
        )
        return residual, means
    rows = 2 if (gate is not None and tokens < _GATED_ROWS4_MIN_TOKENS) else 4
    grid = (min(_NPU_NUM_VECTOR_CORES, triton.cdiv(tokens, rows)),)
    _minimax_h3_residual_mean_square_persistent_kernel[grid](
        hidden,
        residual,
        means,
        indices,
        gate,
        branch,
        tokens,
        hidden.stride(1),
        gate_stride,
        branch_stride,
        rows=rows,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return residual, means
