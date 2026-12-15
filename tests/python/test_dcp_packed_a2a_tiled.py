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
"""Tests for tiled large-batch online LSE combine and NPUGraph replay in dcp_packed_a2a."""

from __future__ import annotations

import pytest
import torch


def _reference_merge(output: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(lse)
    safe_lse = lse.masked_fill(~finite, float("-inf"))
    weights = torch.nan_to_num(torch.softmax(safe_lse, dim=0), nan=0.0)
    safe_output = torch.where(finite.unsqueeze(-1), output.float(), 0.0)
    return (safe_output * weights.unsqueeze(-1)).sum(0).to(output.dtype)


def test_dcp_packed_a2a_tiled_large_batch_and_graph() -> None:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("NPU unavailable")
    from xllm.python.kernels_npu.triton.dcp_packed_a2a import (
        fused_dcp_lse_combine,
        pack_dcp_output_lse,
    )

    device = torch.device(f"npu:{torch_npu.npu.current_device()}")
    torch.manual_seed(60)
    dcp_size = 4
    # Exercise tiled combine path (total_rows >= 1024) for both GQA (D=128) and MLA (D=512) including non-multiples & NaN/Inf LSE.
    for num_tokens, num_heads, head_dim, scatter_dim in (
        (257, 16, 128, 1),
        (132, 32, 512, 1),
        (520, 8, 128, 0),
    ):
        outputs = [
            torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=device) for _ in range(dcp_size)
        ]
        lses = [torch.randn(num_tokens, num_heads, dtype=torch.float32, device=device) * 6.0 for _ in range(dcp_size)]
        # Inject zero, -inf, +inf, and NaN LSE rows to verify edge cases in bitpack + online combine.
        lses[0][0, :] = 0.0
        lses[1][1, :] = float("-inf")
        lses[2][2, :] = float("nan")
        lses[3][3, :] = float("inf")

        packed = [pack_dcp_output_lse(out, lse, dcp_size, scatter_dim) for out, lse in zip(outputs, lses)]
        my_rank = 1
        recv = torch.stack([p[my_rank] for p in packed], dim=0).contiguous()
        merged = fused_dcp_lse_combine(recv, head_dim, scatter_dim)
        torch.npu.synchronize()

        if scatter_dim == 1:
            local_h = num_heads // dcp_size
            s, e = my_rank * local_h, (my_rank + 1) * local_h
            shard_out = torch.stack([o[:, s:e] for o in outputs], dim=0)
            shard_lse = torch.stack([lse[:, s:e] for lse in lses], dim=0)
        else:
            local_t = num_tokens // dcp_size
            s, e = my_rank * local_t, (my_rank + 1) * local_t
            shard_out = torch.stack([o[s:e] for o in outputs], dim=0)
            shard_lse = torch.stack([lse[s:e] for lse in lses], dim=0)
        expected = _reference_merge(shard_out, shard_lse)
        torch.testing.assert_close(merged, expected, atol=2e-2, rtol=2e-2)

    # Verify NPUGraph capture and replay for pack + tiled combine.
    out_g = torch.randn(256, 16, 128, dtype=torch.bfloat16, device=device)
    lse_g = torch.randn(256, 16, dtype=torch.float32, device=device) * 4.0
    send_g = torch.empty((4, 4, 256, 132), dtype=torch.bfloat16, device=device)
    comb_g = torch.empty((256, 4, 128), dtype=torch.bfloat16, device=device)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        pack_dcp_output_lse(out_g, lse_g, 4, 1, send=send_g)
        fused_dcp_lse_combine(send_g, 128, 1, output=comb_g)
    out_g.copy_(torch.randn_like(out_g))
    lse_g.copy_(torch.randn_like(lse_g) * 4.0)
    graph.replay()
    torch.npu.synchronize()
    ref_send = pack_dcp_output_lse(out_g, lse_g, 4, 1)
    ref_comb = fused_dcp_lse_combine(ref_send, 128, 1)
    assert torch.equal(send_g, ref_send)
    assert torch.equal(comb_g, ref_comb)
    del graph
    torch.npu.empty_cache()
