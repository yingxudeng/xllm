"""Fused causal grouped convolution Triton kernel for DFlash2 draft layers on Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48


@triton.jit
def _dflash2_grouped_conv_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    out_ptr,
    num_tokens,
    num_groups,
    num_decode_tokens_per_req,
    x_stride_t,
    delta_stride_t,
    delta_stride_tap,
    base_stride_tap,
    out_stride_t,
    GROUP_SIZE: tl.constexpr,
    TAPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    g_blocks = tl.cdiv(num_groups, BLOCK_G)
    total_tasks = num_tokens * g_blocks
    g_offs = tl.arange(0, BLOCK_G)
    e_offs = tl.arange(0, GROUP_SIZE)

    for task in range(pid, total_tasks, num_progs):
        t = task // g_blocks
        gb = task - t * g_blocks
        gs = gb * BLOCK_G + g_offs
        g_mask = gs < num_groups
        pos_in_req = t % num_decode_tokens_per_req
        col_offs = gs[:, None] * GROUP_SIZE + e_offs[None, :]

        acc = tl.zeros((BLOCK_G, GROUP_SIZE), dtype=tl.float32)
        for tap in tl.static_range(0, TAPS):
            valid = (pos_in_req >= tap) & (t >= tap)
            d_val = tl.load(
                delta_ptr + t * delta_stride_t + tap * delta_stride_tap + gs,
                mask=g_mask,
                other=0.0,
            ).to(tl.float32)
            b_val = tl.load(
                base_ptr + tap * base_stride_tap + col_offs,
                mask=g_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            src_t = tl.maximum(t - tap, 0)
            x_val = tl.load(
                x_ptr + src_t * x_stride_t + col_offs,
                mask=g_mask[:, None] & valid,
                other=0.0,
            ).to(tl.float32)
            coeff = b_val + d_val[:, None]
            acc += tl.where(valid, coeff * x_val, 0.0)

        tl.store(
            out_ptr + t * out_stride_t + col_offs,
            acc.to(out_ptr.dtype.element_ty),
            mask=g_mask[:, None],
        )


def supports_triton_dflash2_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base_side: torch.Tensor,
    group_size: int,
) -> bool:
    """Return True when inputs match the fused NPU Triton DFlash2 grouped conv contract."""
    if hidden_states.device.type != "npu" or hidden_states.numel() == 0:
        return False
    if delta.device != hidden_states.device or base_side.device != hidden_states.device:
        return False
    if hidden_states.ndim != 2 or delta.ndim != 3 or base_side.ndim != 2:
        return False
    taps = delta.size(1)
    if taps <= 0 or taps > 8:
        return False
    if group_size <= 0 or group_size > 512 or (group_size & (group_size - 1)) != 0:
        return False
    if hidden_states.stride(-1) != 1 or delta.stride(-1) != 1 or base_side.stride(-1) != 1:
        return False
    return hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)


def triton_dflash2_grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base_side: torch.Tensor,
    num_decode_tokens_per_req: int,
    group_size: int,
) -> torch.Tensor:
    """Compute causal grouped convolution in one fused NPU Triton pass without [T, taps, H] staging."""
    num_tokens, hidden_size = hidden_states.shape
    taps = delta.size(1)
    num_groups = hidden_size // group_size
    out = torch.empty_like(hidden_states)
    block_g = max(1, min(triton.next_power_of_2(num_groups), 1024 // group_size))
    g_blocks = triton.cdiv(num_groups, block_g)
    grid = (min(_NUM_VECTOR_CORES, num_tokens * g_blocks),)
    _dflash2_grouped_conv_kernel[grid](
        hidden_states,
        delta,
        base_side,
        out,
        num_tokens,
        num_groups,
        num_decode_tokens_per_req,
        hidden_states.stride(0),
        delta.stride(0),
        delta.stride(1),
        base_side.stride(0),
        out.stride(0),
        GROUP_SIZE=group_size,
        TAPS=taps,
        BLOCK_G=block_g,
    )
    return out
