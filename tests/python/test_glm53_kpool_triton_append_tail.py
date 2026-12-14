# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Bit-exact parity tests for Triton GLM-5.3-Flash kPool append_causal_tail."""

from __future__ import annotations

import pytest
import torch

from xllm.python.models.glm5_next_kpool import append_causal_tail


def _ref_append_causal_tail(
    selected_indices: torch.Tensor,
    query_positions: torch.Tensor,
    rate: int,
) -> torch.Tensor:
    tail_width = rate - 1
    if tail_width <= 0:
        return selected_indices
    positions = query_positions.to(torch.int64)
    offsets = torch.arange(tail_width, dtype=torch.int64, device=positions.device)
    tail_start = torch.div(positions + 1, rate, rounding_mode="floor") * rate
    tail = tail_start[..., None] + offsets
    tail = tail.masked_fill((tail > positions[..., None]) | (positions[..., None] < 0), -1)
    combined = torch.cat([selected_indices, tail], dim=-1)
    pack_order = torch.argsort((combined < 0).to(torch.int8), dim=-1, stable=True)
    return torch.gather(combined, dim=-1, index=pack_order)


def test_append_causal_tail_cpu_fallback() -> None:
    sel = torch.tensor([[5, -1, 2, -1], [-1, -1, 0, 1]], dtype=torch.int32)
    pos = torch.tensor([10, -1], dtype=torch.int64)
    for rate in (1, 3, 4, 16):
        out = append_causal_tail(sel, pos, rate)
        ref = _ref_append_causal_tail(sel, pos, rate)
        assert out.dtype == ref.dtype and torch.equal(out, ref)


def test_append_causal_tail_triton_npu_parity() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    for sel_dtype in (torch.int32, torch.int64):
        for pos_dtype in (torch.int32, torch.int64):
            for rate in (1, 3, 4, 16):
                # 2D with edge positions (-5, -1, 0, 1, 2, 3, 4, ...) and holes (-1)
                sel = torch.randint(-64, 4096, (19, 2048), dtype=sel_dtype, device="npu")
                sel[sel < 0] = -1
                pos = torch.cat(
                    [
                        torch.tensor([-5, -1, 0, 1, 2, 3, 4, 15, 16], dtype=pos_dtype, device="npu"),
                        torch.randint(0, 8192, (10,), dtype=pos_dtype, device="npu"),
                    ]
                )
                out = append_causal_tail(sel, pos, rate)
                ref = _ref_append_causal_tail(sel, pos, rate)
                assert out.dtype == ref.dtype and torch.equal(out, ref)

                # 3D leading shape + non-contiguous slice
                sel3 = torch.randint(-10, 1024, (4, 3, 64), dtype=sel_dtype, device="npu")
                sel3[sel3 < 0] = -1
                pos3 = torch.randint(-2, 1024, (4, 3), dtype=pos_dtype, device="npu")
                out3 = append_causal_tail(sel3[:, :, ::2], pos3, rate)
                ref3 = _ref_append_causal_tail(sel3[:, :, ::2], pos3, rate)
                assert out3.dtype == ref3.dtype and torch.equal(out3, ref3)

                # Empty batch fallback
                empty_sel = torch.empty((0, 64), dtype=sel_dtype, device="npu")
                empty_pos = torch.empty((0,), dtype=pos_dtype, device="npu")
                assert torch.equal(
                    append_causal_tail(empty_sel, empty_pos, rate),
                    _ref_append_causal_tail(empty_sel, empty_pos, rate),
                )
