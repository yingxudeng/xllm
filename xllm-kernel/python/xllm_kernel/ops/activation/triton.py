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

"""Triton Ascend packed SwiGLU."""

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch
    import triton
    import triton.language as tl

    from xllm_kernel.ops.activation import SWIGLU_CONTRACT

    _NPU_NUM_VECTOR_CORES = 48
    _PERSISTENT_MIN_ELEMENTS = 6_000_000

    @triton.jit
    def _swiglu_kernel(
        projected: tl.tensor,
        output: tl.tensor,
        projected_stride: tl.tensor,
        width: tl.constexpr,
        block_size: tl.constexpr,
    ) -> None:
        # A packed projection can span more than 2**31 elements on long clips.
        token = tl.program_id(0).to(tl.int64)
        column = tl.arange(0, block_size)
        valid = column < width
        offsets = token * projected_stride + column
        up = tl.load(projected + offsets, valid, 0).to(tl.float32)
        gate = tl.load(projected + offsets + width, valid, 0).to(tl.float32)
        activated = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        tl.store(output + token * width + column, up * activated, valid)

    @triton.jit(do_not_specialize=["tokens", "projected_stride"])
    def _swiglu_persistent_kernel(
        projected: tl.tensor,
        output: tl.tensor,
        tokens: tl.tensor,
        projected_stride: tl.tensor,
        width: tl.constexpr,
        block_c: tl.constexpr,
        block_r: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        nprogs = tl.num_programs(0)
        num_r_tiles = (tokens + block_r - 1) // block_r
        num_c_tiles = (width + block_c - 1) // block_c
        total_tiles = num_r_tiles * num_c_tiles
        tiles_per_core = (total_tiles + nprogs - 1) // nprogs
        start_tile = pid * tiles_per_core
        end_tile = tl.minimum(start_tile + tiles_per_core, total_tiles)
        r_local = tl.arange(0, block_r)[:, None]
        c_local = tl.arange(0, block_c)[None, :]
        tile = start_tile
        while tile < end_tile:
            r_tile = tile // num_c_tiles
            c_tile = tile - r_tile * num_c_tiles
            rows = r_tile * block_r + r_local
            cols = c_tile * block_c + c_local
            valid = (rows < tokens) & (cols < width)
            rows64 = rows.to(tl.int64)
            offsets = rows64 * projected_stride + cols
            up = tl.load(projected + offsets, valid, 0).to(tl.float32)
            gate = tl.load(projected + offsets + width, valid, 0).to(tl.float32)
            activated = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
            tl.store(output + rows64 * width + cols, up * activated, valid)
            tile += 1

    @register_kernel(
        name="npu.triton.swiglu",
        platform=PlatformEnum.NPU,
        execution_modes=("eager",),
        input_domain="BF16 NPU [1, tokens, 2 * width] packed as (up, gate).",
        solution="triton",
        variant="jit",
        binding="python",
        contract=SWIGLU_CONTRACT,
    )
    def swiglu(projected: torch.Tensor) -> torch.Tensor:
        """Activate a projection packed in up, gate order."""
        if (
            projected.device.type != "npu"
            or projected.dtype != torch.bfloat16
            or projected.ndim != 3
            or projected.shape[0] != 1
            or projected.numel() == 0
            or projected.shape[-1] % 2
            or projected.stride(-1) != 1
        ):
            raise ValueError("SwiGLU requires nonempty BF16 NPU [1, tokens, 2 * width] with a unit last stride")
        _, tokens, packed_width = projected.shape
        width = packed_width // 2
        output = projected.new_empty((1, tokens, width))
        # Power-of-two widths already fill a single unmasked 1D vector tile; non-power-of-two
        # DiT FFN widths (e.g. 1792/3584/7168/9216/12288/14336) waste 33-78% of vector lanes
        # in next_power_of_2(width) and benefit from persistent 2D tiling across 48 vector cores.
        if (width & (width - 1)) != 0 and tokens * width >= _PERSISTENT_MIN_ELEMENTS:
            if width >= 12288:
                block_r, block_c = 4, 2048
            else:
                block_r, block_c = 8, 1024
            num_tiles = triton.cdiv(tokens, block_r) * triton.cdiv(width, block_c)
            _swiglu_persistent_kernel[(min(_NPU_NUM_VECTOR_CORES, num_tiles),)](
                projected,
                output,
                tokens,
                projected.stride(1),
                width=width,
                block_c=block_c,
                block_r=block_r,
                enable_fp_fusion=False,
            )
            return output
        _swiglu_kernel[(tokens,)](
            projected,
            output,
            projected.stride(1),
            width,
            triton.next_power_of_2(width),
            num_warps=8,
            enable_fp_fusion=False,
        )
        return output
