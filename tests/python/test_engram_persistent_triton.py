# Copyright 2026 The xLLM Authors. All Rights Reserved.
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
# ==============================================================================
"""Tests for persistent 48-core Triton Engram lookup_int8 and engram_gate kernels."""

from __future__ import annotations

import pytest
import torch
import triton


def test_engram_persistent_lookup_and_gate_bit_exact() -> None:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("NPU unavailable")
    from xllm_kernel.ops.engram._triton.deepseek_v41_engram import (
        _engram_gate_kernel,
        _lookup_kernel,
        engram_gate,
        lookup_int8,
    )

    device = torch.device(f"npu:{torch_npu.npu.current_device()}")
    torch.manual_seed(23)

    # 1. lookup_int8: verify both E8M0 and FP32 scales, out-of-range ownership, head_start offset, and NPUGraph.
    vocab = 4096
    for local_heads, width, quant_block, e8m0 in (
        (16, 128, 32, True),
        (24, 256, 32, True),
        (16, 128, 32, False),
    ):
        weight = torch.randint(-127, 127, (vocab, width), device=device, dtype=torch.int8)
        scale = (
            torch.randint(118, 132, (vocab, width // quant_block), device=device, dtype=torch.uint8)
            if e8m0
            else torch.rand(vocab, width // quant_block, device=device, dtype=torch.float32)
        )
        # Include out-of-range indices (< start and >= end) to test ownership masking.
        idx = torch.randint(-64, vocab + 256, (64, local_heads + 4), device=device, dtype=torch.int32)
        got = lookup_int8(idx, weight, scale, 2, local_heads, 128, vocab - 128, width, quant_block, e8m0=e8m0)
        ref = torch.empty_like(got)
        _lookup_kernel[(idx.size(0) * local_heads,)](
            idx,
            weight,
            scale,
            ref,
            idx.stride(0),
            idx.stride(1),
            2,
            idx.size(1),
            local_heads,
            128,
            vocab - 128,
            width,
            triton.next_power_of_2(width),
            quant_block,
            False,
            e8m0,
        )
        assert torch.equal(got, ref)

    # Verify NPUGraph capture/replay on lookup_int8 (total_rows=512 threshold).
    w_g = torch.randint(-127, 127, (vocab, 128), device=device, dtype=torch.int8)
    s_g = torch.randint(120, 130, (vocab, 4), device=device, dtype=torch.uint8)
    idx_g = torch.randint(0, vocab, (32, 16), device=device, dtype=torch.int32)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_g = lookup_int8(idx_g, w_g, s_g, 0, 16, 0, vocab, 128, 32, e8m0=True)
    idx_g.copy_(torch.randint(0, vocab, (32, 16), device=device, dtype=torch.int32))
    graph.replay()
    torch.npu.synchronize()
    ref_g = torch.empty_like(out_g)
    _lookup_kernel[(32 * 16,)](
        idx_g, w_g, s_g, ref_g, idx_g.stride(0), idx_g.stride(1), 0, 16, 16, 0, vocab, 128, 128, 32, False, True
    )
    assert torch.equal(out_g, ref_g)
    del graph

    # 2. engram_gate: verify bit-exactness across active/masked tokens and non-power-of-two dim=7168.
    for tokens in (128, 257):
        res = torch.randn(tokens, 4, 7168, device=device, dtype=torch.bfloat16)
        gh = torch.randn(tokens, 4, 7168, device=device, dtype=torch.bfloat16)
        proj = torch.randn(tokens, 5, 7168, device=device, dtype=torch.bfloat16)
        qw = torch.randn(4, 7168, device=device, dtype=torch.bfloat16)
        kw = torch.randn(4, 7168, device=device, dtype=torch.bfloat16)
        mask = (torch.arange(tokens, device=device) % 3) != 0
        got_gate = engram_gate(res, gh, proj, qw, kw, mask, 1e-6, 1e-6)
        ref_gate = torch.empty_like(res)
        _engram_gate_kernel[(tokens * 4,)](
            res, gh, proj, qw, kw, mask, ref_gate, 1e-6, 1e-6, 4, 7168, 8192, enable_fp_fusion=False
        )
        assert torch.equal(got_gate, ref_gate)
    torch.npu.empty_cache()
