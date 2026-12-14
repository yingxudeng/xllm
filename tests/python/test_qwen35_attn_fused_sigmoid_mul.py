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

from __future__ import annotations

import importlib.util
from unittest.mock import patch

import pytest
import torch

from xllm.python.layers.npu.qwen3_5 import attention as npu_attn_mod


def _has_npu_triton() -> bool:
    if importlib.util.find_spec("triton") is None:
        return False
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _make_stub_attn(q_size: int) -> npu_attn_mod.NpuQwen3_5Attention:
    attn = object.__new__(npu_attn_mod.NpuQwen3_5Attention)
    torch.nn.Module.__init__(attn)
    attn.use_fused_qkv = True
    attn.q_size = q_size
    attn.kv_size = q_size // 4
    attn.num_heads = q_size // 256
    attn.num_kv_heads = max(1, attn.num_heads // 4)
    attn.head_dim = 256
    attn._mrope_gather_pattern = (0, 1, 2)
    attn.cfg = type("Cfg", (), {"rms_norm_eps": 1e-6})()
    attn.q_norm = type("Norm", (), {"weight": torch.ones(256)})()
    attn.k_norm = type("Norm", (), {"weight": torch.ones(256)})()
    attn.qkv_proj = lambda h: h
    attn.o_proj = lambda y: y
    return attn


@pytest.mark.skipif(not _has_npu_triton(), reason="Ascend NPU + Triton required")
def test_npu_fused_sigmoid_mul_gating_and_parity() -> None:
    from xllm.python import kernels
    from xllm.python.kernels_npu.triton.fused_sigmoid_mul import fused_sigmoid_mul as triton_fsm

    device = torch.device("npu:0")
    torch.manual_seed(0)

    q_size = 4096
    attn = _make_stub_attn(q_size)
    calls: list[int] = []

    def recording_fsm(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        calls.append(x.numel())
        return triton_fsm(x, g)

    for num_tokens, graph_flag, expect_call in (
        (1, False, False),
        (64, False, False),
        (1, True, True),
        (64, True, True),
    ):
        q_out = torch.randn(num_tokens, q_size, dtype=torch.bfloat16, device=device)
        gate = torch.randn(num_tokens, q_size, dtype=torch.bfloat16, device=device)
        ref = q_out * torch.sigmoid(gate)
        dummy_q = torch.empty(num_tokens, attn.num_heads, attn.head_dim, dtype=torch.bfloat16, device=device)
        dummy_kv = torch.empty(num_tokens, attn.num_kv_heads, attn.head_dim, dtype=torch.bfloat16, device=device)
        attn.attn = lambda q, k, v, _o=q_out: _o.clone()

        calls.clear()
        with (
            patch.object(kernels, "split_qkv_rmsnorm_mrope", return_value=(dummy_q, dummy_kv, dummy_kv, gate.clone())),
            patch.object(kernels, "fused_sigmoid_mul", side_effect=recording_fsm),
            patch.object(npu_attn_mod, "in_acl_graph", return_value=graph_flag),
        ):
            actual = attn.forward(
                torch.empty(num_tokens, 1, dtype=torch.bfloat16, device=device),
                torch.zeros(num_tokens, dtype=torch.int64, device=device),
                mrope_cos_sin=torch.empty(1, device=device),
            )
        assert bool(calls) is expect_call
        cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), actual.float().flatten(), dim=0).item()
        assert cos >= 0.99999

    # Small numel (< 4096) in graph stays on PyTorch path.
    attn_small = _make_stub_attn(2048)
    q_out_s = torch.randn(1, 2048, dtype=torch.bfloat16, device=device)
    gate_s = torch.randn(1, 2048, dtype=torch.bfloat16, device=device)
    dummy_qs = torch.empty(1, attn_small.num_heads, attn_small.head_dim, dtype=torch.bfloat16, device=device)
    dummy_kvs = torch.empty(1, attn_small.num_kv_heads, attn_small.head_dim, dtype=torch.bfloat16, device=device)
    attn_small.attn = lambda q, k, v: q_out_s.clone()
    calls.clear()
    with (
        patch.object(kernels, "split_qkv_rmsnorm_mrope", return_value=(dummy_qs, dummy_kvs, dummy_kvs, gate_s.clone())),
        patch.object(kernels, "fused_sigmoid_mul", side_effect=recording_fsm),
        patch.object(npu_attn_mod, "in_acl_graph", return_value=True),
    ):
        _ = attn_small.forward(
            torch.empty(1, 1, dtype=torch.bfloat16, device=device),
            torch.zeros(1, dtype=torch.int64, device=device),
            mrope_cos_sin=torch.empty(1, device=device),
        )
    assert calls == []
