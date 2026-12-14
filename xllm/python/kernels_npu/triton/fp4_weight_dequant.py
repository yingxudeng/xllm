"""Fused packed FP4 (E2M1) group-32 weight dequantization Triton kernel for Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48


@triton.jit
def _decode_fp4_nibble(n):
    sign = tl.where((n & 8) != 0, -1.0, 1.0)
    code = n & 7
    val = tl.where(
        code == 0,
        0.0,
        tl.where(
            code == 1,
            0.5,
            tl.where(
                code == 2,
                1.0,
                tl.where(
                    code == 3,
                    1.5,
                    tl.where(
                        code == 4,
                        2.0,
                        tl.where(code == 5, 3.0, tl.where(code == 6, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    return sign * val


@triton.jit
def _dequant_fp4_group32_kernel(
    w_ptr,
    s_ptr,
    out_ptr,
    num_rows,
    num_groups,
    w_stride_r,
    s_stride_r,
    out_stride_r,
    BLOCK_G: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    g_blocks = tl.cdiv(num_groups, BLOCK_G)
    total_tasks = num_rows * g_blocks
    g_base = tl.arange(0, BLOCK_G)
    b_offs = tl.arange(0, 16)
    o_offs = tl.arange(0, 32)

    for task in range(pid, total_tasks, num_progs):
        r = task // g_blocks
        gb = task - r * g_blocks
        gs = gb * BLOCK_G + g_base
        g_mask = gs < num_groups

        # UE8M0 scale = 2^(s_u8 - 127): exact IEEE-754 bitcast for s_u8 > 0, 2^-127 for s_u8 == 0.
        s_u8 = tl.load(s_ptr + r * s_stride_r + gs, mask=g_mask, other=127).to(tl.int32)
        s_f32 = tl.where(s_u8 > 0, (s_u8 << 23).to(tl.float32, bitcast=True), 5.877471754111438e-39)

        byte_offs = gs[:, None] * 16 + b_offs[None, :]
        packed = tl.load(w_ptr + r * w_stride_r + byte_offs, mask=g_mask[:, None], other=0).to(tl.int32)
        lo = _decode_fp4_nibble(packed & 0x0F) * s_f32[:, None]
        hi = _decode_fp4_nibble((packed >> 4) & 0x0F) * s_f32[:, None]
        out_vals = tl.reshape(tl.join(lo, hi), (BLOCK_G, 32)).to(tl.bfloat16)
        out_offs = gs[:, None] * 32 + o_offs[None, :]
        tl.store(out_ptr + r * out_stride_r + out_offs, out_vals, mask=g_mask[:, None])


def supports_triton_dequant_fp4_group(weight_i8: torch.Tensor, scale_u8: torch.Tensor) -> bool:
    """Return True when packed FP4 weight and UE8M0 scale match the fused NPU Triton contract."""
    if weight_i8.device.type != "npu" or weight_i8.numel() == 0 or scale_u8.device != weight_i8.device:
        return False
    if weight_i8.ndim < 1 or scale_u8.ndim != weight_i8.ndim:
        return False
    if weight_i8.shape[:-1] != scale_u8.shape[:-1]:
        return False
    if weight_i8.element_size() != 1 or scale_u8.dtype != torch.uint8:
        return False
    in_dim = 2 * weight_i8.size(-1)
    if in_dim % 32 != 0 or scale_u8.size(-1) != in_dim // 32:
        return False
    return weight_i8.is_contiguous() and scale_u8.is_contiguous()


def triton_dequant_fp4_group(weight_i8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize packed FP4 E2M1 group-32 weights directly into BF16 in one NPU Triton pass."""
    packed = weight_i8 if weight_i8.dtype == torch.uint8 else weight_i8.view(torch.uint8)
    orig_shape = packed.shape
    in_dim = 2 * orig_shape[-1]
    num_groups = in_dim // 32
    flat_w = packed.reshape(-1, orig_shape[-1])
    flat_s = scale_u8.reshape(-1, num_groups)
    num_rows = flat_w.shape[0]
    out = torch.empty((num_rows, in_dim), dtype=torch.bfloat16, device=packed.device)
    block_g = 8
    grid = (min(_NUM_VECTOR_CORES, num_rows * triton.cdiv(num_groups, block_g)),)
    _dequant_fp4_group32_kernel[grid](
        flat_w,
        flat_s,
        out,
        num_rows,
        num_groups,
        flat_w.stride(0),
        flat_s.stride(0),
        out.stride(0),
        BLOCK_G=block_g,
    )
    return out.view(*orig_shape[:-1], in_dim)
