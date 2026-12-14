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

"""Tests for DeepSeek-V4 shared dynamic_quant and o_a_proj matmul_ein_sum."""

from __future__ import annotations

import pytest
import torch


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return bool(hasattr(torch, "npu") and torch.npu.is_available())


def test_o_a_bmm_weight_pack_is_idempotent_and_matches_einsum_cpu() -> None:
    from xllm.python.models.deepseek_v4 import DeepseekV4Attention

    attn = object.__new__(DeepseekV4Attention)
    torch.nn.Module.__init__(attn)
    attn.n_local_groups = 4
    attn.o_lora_rank = 16
    attn._o_a_bmm_weight_prepared = False
    attn.o_a_proj = torch.nn.Linear(32, 4 * 16, bias=False, dtype=torch.bfloat16)

    raw_weight = attn.o_a_proj.weight.detach().clone()
    out = torch.randn(7, 4, 32, dtype=torch.bfloat16)
    expected = torch.einsum("tgd,grd->tgr", out, raw_weight.view(4, 16, 32))

    attn._prepare_o_a_bmm_weight()
    packed_shape = tuple(attn.o_a_proj.weight.shape)
    assert packed_shape == (4, 32, 16)
    # Idempotency check
    attn._prepare_o_a_bmm_weight()
    assert tuple(attn.o_a_proj.weight.shape) == packed_shape

    actual = torch.bmm(out.transpose(0, 1), attn.o_a_proj.weight).transpose(0, 1)
    assert torch.allclose(actual, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_deepseek_v4_o_a_bmm_and_shared_quant_parity_on_npu() -> None:
    import torch_npu  # noqa: F401
    from xllm_kernel.ops.gemm import matmul_ein_sum

    from xllm.python import kernels
    from xllm.python.models.deepseek_v32 import W8A8DynamicLinear

    device = torch.device("npu")
    torch.manual_seed(0)

    # 1. o_a_proj: matmul_ein_sum vs torch.einsum (DeepSeek-V4 TP=4 shape: 2 local groups, in=4096, rank=1024)
    n_groups, o_in, o_rank = 2, 4096, 1024
    raw_w = torch.randn(n_groups * o_rank, o_in, dtype=torch.bfloat16, device=device) * 0.02
    wo_a = raw_w.view(n_groups, o_rank, o_in)
    wo_a_bmm = wo_a.transpose(1, 2).contiguous()
    for t in (1, 16, 128):
        x = torch.randn(t, n_groups, o_in, dtype=torch.bfloat16, device=device)
        ref = torch.einsum("tgd,grd->tgr", x, wo_a)
        got = matmul_ein_sum(x, wo_a_bmm)
        cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item()
        assert cos > 0.9999, f"T={t} cos={cos}"
        assert torch.allclose(got, ref, atol=2e-2, rtol=2e-2)

    # 2. Shared dynamic_quant(hidden) across q_a_proj and kv_proj is bit-exact
    q_a = W8A8DynamicLinear(7168, 1536, device, transpose_weight_after_loading=False)
    kv = W8A8DynamicLinear(7168, 512, device, transpose_weight_after_loading=False)
    with torch.no_grad():
        for m in (q_a, kv):
            m.weight.copy_(torch.randint(-64, 64, m.weight.shape, dtype=torch.int8, device=device))
            m.weight_scale.copy_(torch.rand(m.weight_scale.shape, dtype=torch.bfloat16, device=device) * 0.02 + 0.005)
            m.weight_offset.zero_()
            m.process_weights_after_loading()
    hidden = torch.randn(32, 7168, dtype=torch.bfloat16, device=device)
    ref_qa = q_a(hidden)
    ref_kv = kv(hidden)
    h_i8, h_scale = kernels.dynamic_quant(hidden)
    got_qa = q_a.forward_quantized(h_i8, h_scale)
    got_kv = kv.forward_quantized(h_i8, h_scale)
    assert torch.equal(got_qa, ref_qa)
    assert torch.equal(got_kv, ref_kv)
