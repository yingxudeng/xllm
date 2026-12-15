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
"""Unit tests for persistent 2D-tiled NPU Triton packed SwiGLU."""

from __future__ import annotations

import pytest
import torch


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return bool(torch.npu.is_available())


def _reference_swiglu(projected: torch.Tensor) -> torch.Tensor:
    import triton
    from xllm_kernel.ops.activation.triton import _swiglu_kernel

    _, tokens, packed_width = projected.shape
    width = packed_width // 2
    output = projected.new_empty((1, tokens, width))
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


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize(
    ("tokens", "width"),
    [
        (1, 3584),
        (64, 7168),
        (2048, 3584),
        (2048, 7168),
        (2048, 9216),
        (2048, 14336),
        (4099, 1792),
        (1024, 4096),
        (1024, 8192),
        (3001, 3075),
    ],
)
def test_swiglu_persistent_matches_reference_bit_exact(tokens: int, width: int) -> None:
    from xllm_kernel.ops.activation.triton import swiglu

    device = torch.device("npu:0")
    torch.manual_seed(tokens + width)
    projected = torch.randn((1, tokens, 2 * width), dtype=torch.bfloat16, device=device)
    actual = swiglu(projected)
    expected = _reference_swiglu(projected)
    assert actual.shape == expected.shape
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
def test_swiglu_noncontiguous_stride_validation_and_npu_graph() -> None:
    from xllm_kernel.ops.activation.triton import swiglu

    device = torch.device("npu:0")
    torch.manual_seed(19)
    # Non-contiguous row stride (> 2 * width) via padded slice.
    backing = torch.randn((1, 2048, 2 * 7168 + 64), dtype=torch.bfloat16, device=device)
    strided = backing[:, :, : 2 * 7168]
    assert strided.stride(1) == 2 * 7168 + 64
    assert torch.equal(swiglu(strided), _reference_swiglu(strided))

    # Validation errors remain unchanged.
    with pytest.raises(ValueError, match="SwiGLU requires"):
        swiglu(torch.randn((1, 4, 16), dtype=torch.float16, device=device))
    with pytest.raises(ValueError, match="SwiGLU requires"):
        swiglu(torch.randn((2, 4, 16), dtype=torch.bfloat16, device=device))
    with pytest.raises(ValueError, match="SwiGLU requires"):
        swiglu(torch.empty((1, 0, 16), dtype=torch.bfloat16, device=device))

    # Real NPUGraph capture + replay on both block regimes (7168 and 14336).
    for width in (7168, 14336):
        x = torch.randn((1, 2048, 2 * width), dtype=torch.bfloat16, device=device)
        expected = _reference_swiglu(x)
        _ = swiglu(x)
        torch.npu.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            out = swiglu(x)
        torch.npu.synchronize()
        g.replay()
        torch.npu.synchronize()
        assert torch.equal(out, expected)
        del g, out
        torch.npu.empty_cache()
