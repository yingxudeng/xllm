# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fused Triton FP8 E4M3 group-32 activation quantize-dequantize for Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .utils import get_vectorcore_num

_DEFAULT_VECTORCORES = 48


@triton.jit
def _fp8_act_qdq_g32_kernel(
    x_ptr,
    out_ptr,
    num_groups,
    BLOCK_G: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    c_offs = tl.arange(0, 32)[None, :]
    g_step = num_progs * BLOCK_G

    g_start = pid * BLOCK_G
    while g_start < num_groups:
        g_offs = g_start + tl.arange(0, BLOCK_G)[:, None]
        mask = g_offs < num_groups
        offs = g_offs * 32 + c_offs
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
        scaled_amax = amax * (1.0 / 448.0)
        bits_a = scaled_amax.to(tl.int32, bitcast=True)
        exp_a = ((bits_a >> 23) & 0xFF) - 127 + tl.where((bits_a & 0x7FFFFF) != 0, 1, 0)
        scale = ((exp_a + 127) << 23).to(tl.float32, bitcast=True)
        scale_2d = scale[:, None]

        norm = tl.minimum(tl.maximum(x / scale_2d, -448.0), 448.0)
        mag = tl.minimum(tl.abs(norm), 448.0)

        bits_m = mag.to(tl.int32, bitcast=True)
        exp_field = (bits_m >> 23) & 0xFF
        step_exp = tl.where(exp_field > 0, exp_field - 130, -4)
        step = ((step_exp + 127) << 23).to(tl.float32, bitcast=True)

        # IEEE round-to-nearest-even matches CPU torch.round and reference E4M3 quantization.
        ratio_n = mag / step
        fl_n = tl.floor(ratio_n)
        frac_n = ratio_n - fl_n
        is_odd_n = (fl_n.to(tl.int32) & 1) != 0
        q_norm = tl.where((frac_n > 0.5) | ((frac_n == 0.5) & is_odd_n), fl_n + 1.0, fl_n)
        normal_val = q_norm * step

        ratio_s = mag * 512.0
        fl_s = tl.floor(ratio_s)
        frac_s = ratio_s - fl_s
        is_odd_s = (fl_s.to(tl.int32) & 1) != 0
        q_sub = tl.where((frac_s > 0.5) | ((frac_s == 0.5) & is_odd_s), fl_s + 1.0, fl_s)
        sub_val = q_sub * (1.0 / 512.0)

        val = tl.where(mag < (1.0 / 64.0), sub_val, normal_val)
        signed = tl.where(norm < 0.0, -val, val)
        y = signed * scale_2d
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)
        g_start += g_step


def fp8_act_qdq_triton(x: torch.Tensor) -> torch.Tensor:
    """Group-32 UE8M0 + E4M3 quantize-dequantize on Ascend NPU in a single kernel launch."""
    xc = x.contiguous()
    out = torch.empty_like(xc)
    num_groups = xc.numel() // 32
    block_g = 32 if num_groups <= 2048 else 64
    num_cores = get_vectorcore_num()
    if num_cores <= 0:
        num_cores = _DEFAULT_VECTORCORES
    grid = (min(triton.cdiv(num_groups, block_g), num_cores),)
    _fp8_act_qdq_g32_kernel[grid](xc, out, num_groups, BLOCK_G=block_g)
    return out
