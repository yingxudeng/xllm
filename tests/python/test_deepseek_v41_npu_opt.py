# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Ascend NPU parity tests for DeepSeek-V4.1 fused RoPE, projections, and MoE."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from xllm_kernel.ops.gemm import matmul_ein_sum

from xllm.python.attention.csa2_attention import apply_interleaved_rope
from xllm.python.models.deepseek_v41 import (
    DeepseekV41Config,
    DeepseekV41MoE,
    DeepseekV41TorchMLP,
)
from xllm.python.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_npu(),
    reason="requires Ascend NPU runtime",
)


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("shape", [(16, 512), (16, 8, 512), (16, 4, 128)])
def test_apply_interleaved_rope_npu_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
    inverse: bool,
    shape: tuple[int, ...],
) -> None:
    device = torch.device("npu")
    gen = torch.Generator().manual_seed(101)
    x = torch.randn(shape, generator=gen, dtype=torch.bfloat16).to(device)
    positions = torch.randint(0, 128, (shape[0],), generator=gen, dtype=torch.int64).to(device)
    angles = torch.randn(128, 32, generator=gen, dtype=torch.float32)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1).to(device=device, dtype=torch.bfloat16)

    monkeypatch.setenv("XLLM_NPU_FUSED_V41", "1")
    fused = apply_interleaved_rope(x, positions, cos_sin, inverse=inverse)
    monkeypatch.setenv("XLLM_NPU_FUSED_V41", "0")
    eager = apply_interleaved_rope(x, positions, cos_sin, inverse=inverse)

    assert fused.data_ptr() != x.data_ptr()
    torch.testing.assert_close(fused, eager, atol=2e-2, rtol=1e-2)


def test_packed_qkv_and_matmul_ein_sum_parity() -> None:
    device = torch.device("npu")
    gen = torch.Generator().manual_seed(202)
    h = torch.randn(1, 1024, generator=gen, dtype=torch.bfloat16).to(device)
    w_q = torch.randn(384, 1024, generator=gen, dtype=torch.bfloat16).to(device) * 0.02
    w_kv = torch.randn(128, 1024, generator=gen, dtype=torch.bfloat16).to(device) * 0.02
    w_pack = torch.cat((w_q, w_kv), dim=0).contiguous()
    q_fused, kv_fused = F.linear(h, w_pack).split((384, 128), dim=-1)
    assert q_fused.is_contiguous() and kv_fused.is_contiguous()
    torch.testing.assert_close(q_fused, F.linear(h, w_q), atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(kv_fused, F.linear(h, w_kv), atol=2e-2, rtol=1e-2)

    out = torch.randn(16, 8, 512, generator=gen, dtype=torch.bfloat16).to(device)
    wo_a = torch.randn(8, 256, 512, generator=gen, dtype=torch.bfloat16).to(device) * 0.05
    ref = torch.einsum("tgd,grd->tgr", out, wo_a)
    got = matmul_ein_sum(out.contiguous(), wo_a.transpose(-2, -1).contiguous())
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("num_tokens", [1, 16])
def test_deepseek_v41_dense_mlp_and_moe_fused_match_eager(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
) -> None:
    device = torch.device("npu")
    cfg = DeepseekV41Config(
        hidden_size=512,
        dense_ffn_intermediate_size=256,
        moe_intermediate_size=128,
        n_routed_experts=8,
        n_activated_experts=2,
        swiglu_limit=7.0,
        dtype=torch.bfloat16,
    )
    gen = torch.Generator().manual_seed(303 + num_tokens)
    x = torch.randn(num_tokens, 512, generator=gen, dtype=torch.bfloat16).to(device)

    mlp = DeepseekV41TorchMLP(cfg, device)
    with torch.no_grad():
        for p in mlp.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.bfloat16) * 0.02)
    monkeypatch.setenv("XLLM_NPU_FUSED_V41", "0")
    ref_mlp = mlp(x)
    mlp.process_weights_after_loading()
    monkeypatch.setenv("XLLM_NPU_FUSED_V41", "1")
    fused_mlp = mlp(x)
    torch.testing.assert_close(fused_mlp, ref_mlp, atol=2e-2, rtol=1e-2)

    moe = DeepseekV41MoE(cfg, device)
    with torch.no_grad():
        for p in moe.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.02)
    monkeypatch.setenv("XLLM_NPU_FUSED_V41", "0")
    ref_moe = moe(x)
    moe.process_weights_after_loading()
    monkeypatch.setenv("XLLM_NPU_FUSED_V41", "1")
    fused_moe = moe(x)
    torch.testing.assert_close(fused_moe, ref_moe, atol=3e-2, rtol=2e-2)
