"""Fused FP4 (E2M1) activation quantize-dequantize Triton kernels for Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_E8M0_GROUPS_PER_BLOCK = 64
_E4M3_GROUPS_PER_BLOCK = 128


@triton.jit
def _round_e2m1_rne(norm):
    """Exact IEEE round-half-to-even onto the FP4 E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}."""
    mag = tl.abs(norm)
    r = tl.where(
        mag <= 0.25,
        0.0,
        tl.where(
            mag < 0.75,
            0.5,
            tl.where(
                mag <= 1.25,
                1.0,
                tl.where(
                    mag < 1.75,
                    1.5,
                    tl.where(
                        mag <= 2.5,
                        2.0,
                        tl.where(
                            mag < 3.5,
                            3.0,
                            tl.where(mag <= 5.0, 4.0, 6.0),
                        ),
                    ),
                ),
            ),
        ),
    )
    return tl.where(norm < 0.0, -r, r)


@triton.jit
def _fp4_act_qdq_e8m0_g32_kernel(
    x_ptr,
    out_ptr,
    num_groups,
    BLOCK_G: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_blocks = tl.cdiv(num_groups, BLOCK_G)
    g_base = tl.arange(0, BLOCK_G)
    c_offs = tl.arange(0, 32)

    for b in range(pid, num_blocks, num_progs):
        g = b * BLOCK_G + g_base
        g_mask = g < num_groups
        offs = g[:, None] * 32 + c_offs[None, :]
        mask = g_mask[:, None]

        vals = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(vals), axis=1), 6.0 * (2.0**-126))
        raw = amax * (1.0 / 6.0)
        bits = raw.to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        scale = ((exp + 127) << 23).to(tl.float32, bitcast=True)

        rounded = _round_e2m1_rne(vals / scale[:, None])
        out = (rounded * scale[:, None]).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, out, mask=mask)


@triton.jit
def _fp4_act_qdq_e4m3_g16_kernel(
    x_ptr,
    out_ptr,
    num_groups,
    BLOCK_G: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_blocks = tl.cdiv(num_groups, BLOCK_G)
    g_base = tl.arange(0, BLOCK_G)
    c_offs = tl.arange(0, 16)

    for b in range(pid, num_blocks, num_progs):
        g = b * BLOCK_G + g_base
        g_mask = g < num_groups
        offs = g[:, None] * 16 + c_offs[None, :]
        mask = g_mask[:, None]

        vals = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(vals), axis=1), 6.0 * (2.0**-9))
        raw_scale = tl.minimum(amax / 6.0, 448.0)

        # Exact IEEE-754 E4M3 round-half-to-even for the group scale.
        sbits = raw_scale.to(tl.int32, bitcast=True)
        exp_field = (sbits >> 23) & 0xFF
        step = (tl.maximum(exp_field - 3, 118) << 23).to(tl.float32, bitcast=True)
        q_raw = raw_scale / step
        fl = tl.floor(q_raw)
        frac = q_raw - fl
        fl_i = fl.to(tl.int32)
        q = tl.where((frac > 0.5) | ((frac == 0.5) & ((fl_i & 1) != 0)), fl + 1.0, fl)
        scale = q * step

        rounded = _round_e2m1_rne(vals / scale[:, None])
        out = (rounded * scale[:, None]).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, out, mask=mask)


def fp4_act_qdq_e8m0_triton(x: torch.Tensor) -> torch.Tensor:
    """Group-32 E8M0-scaled FP4 E2M1 quantize-dequantize in a single Ascend Triton kernel."""
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    num_groups = x_c.numel() // 32
    if num_groups == 0:
        return out
    grid = (min(_NUM_VECTOR_CORES, triton.cdiv(num_groups, _E8M0_GROUPS_PER_BLOCK)),)
    _fp4_act_qdq_e8m0_g32_kernel[grid](x_c, out, num_groups, BLOCK_G=_E8M0_GROUPS_PER_BLOCK)
    return out


def fp4_act_qdq_e4m3_scale_triton(x: torch.Tensor) -> torch.Tensor:
    """Group-16 E4M3-scaled FP4 E2M1 quantize-dequantize in a single Ascend Triton kernel."""
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    num_groups = x_c.numel() // 16
    if num_groups == 0:
        return out
    grid = (min(_NUM_VECTOR_CORES, triton.cdiv(num_groups, _E4M3_GROUPS_PER_BLOCK)),)
    _fp4_act_qdq_e4m3_g16_kernel[grid](x_c, out, num_groups, BLOCK_G=_E4M3_GROUPS_PER_BLOCK)
    return out
