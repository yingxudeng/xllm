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
"""Tests for adaptive row tiling in Triton GDN QKVZBA split."""

from __future__ import annotations

import pytest
import torch


def _reference_split(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = mixed_qkvz.shape[0]
    ratio = num_heads_v // num_heads_qk
    qkvz = mixed_qkvz.view(tokens, num_heads_qk, 256 + 256 * ratio)
    q, k, v, z = torch.split(qkvz, [128, 128, 128 * ratio, 128 * ratio], dim=-1)
    mixed_qkv = torch.cat(
        (q.reshape(tokens, -1), k.reshape(tokens, -1), v.reshape(tokens, -1)),
        dim=-1,
    ).contiguous()
    z_out = z.reshape(tokens, num_heads_v, 128).contiguous()
    ba = mixed_ba.view(tokens, num_heads_qk, 2 * ratio)
    b, a = torch.split(ba, [ratio, ratio], dim=-1)
    return (
        mixed_qkv,
        z_out,
        b.reshape(tokens, num_heads_v).contiguous(),
        a.reshape(tokens, num_heads_v).contiguous(),
    )


def test_gdn_split_adaptive_row_tiling_exact_and_no_runtime_jit(monkeypatch: pytest.MonkeyPatch) -> None:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("NPU unavailable")
    import triton.runtime.jit
    from xllm_kernel import initialize
    from xllm_kernel.ops.attention.gdn import fused_qkvzba_split_reshape_cat

    torch_npu.npu.init()
    initialize(device="npu", operations=("fused_qkvzba_split_reshape_cat",))

    def _forbid_compile(*args, **kwargs):
        raise AssertionError("GDN split compiled after startup warmup")

    monkeypatch.setattr(triton.runtime.jit.JITFunction, "_do_compile", _forbid_compile)

    device = torch.device(f"npu:{torch_npu.npu.current_device()}")
    torch.manual_seed(11)
    # Exercise all 4 GQA ratios and all 3 adaptive row tile regimes (1, 8, 32) including non-multiples.
    for hqk, hv in ((4, 4), (4, 8), (4, 12), (4, 16)):
        for tokens in (1, 17, 385, 1553):
            qkvz = torch.randn(tokens, hqk * 256 + hv * 256, device=device, dtype=torch.bfloat16)
            ba = torch.randn(tokens, hv * 2, device=device, dtype=torch.bfloat16)
            got = fused_qkvzba_split_reshape_cat(qkvz, ba, hqk, hv)
            ref = _reference_split(qkvz, ba, hqk, hv)
            for actual, expected in zip(got, ref):
                assert torch.equal(actual, expected)

    # Verify NPUGraph capture and replay under the 32-row tile regime.
    qkvz = torch.randn(1600, 4 * 256 + 8 * 256, device=device, dtype=torch.bfloat16)
    ba = torch.randn(1600, 16, device=device, dtype=torch.bfloat16)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_g = fused_qkvzba_split_reshape_cat(qkvz, ba, 4, 8)
    qkvz.copy_(torch.randn_like(qkvz))
    ba.copy_(torch.randn_like(ba))
    graph.replay()
    torch.npu.synchronize()
    ref_g = _reference_split(qkvz, ba, 4, 8)
    for actual, expected in zip(out_g, ref_g):
        assert torch.equal(actual, expected)
    del graph
    torch.npu.empty_cache()
