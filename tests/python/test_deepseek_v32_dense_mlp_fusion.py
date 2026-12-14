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

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from xllm.python import kernels
from xllm.python.models.deepseek_v32 import DeepseekV3Config, DeepseekV3MLP


def _tiny_cfg(swiglu_limit: float = 1_000_000.0, intermediate_size: int = 64) -> DeepseekV3Config:
    return DeepseekV3Config.from_dict(
        {
            "hidden_size": 32,
            "intermediate_size": intermediate_size,
            "moe_intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "kv_lora_rank": 16,
            "q_lora_rank": 16,
            "qk_nope_head_dim": 8,
            "qk_rope_head_dim": 8,
            "v_head_dim": 8,
            "vocab_size": 128,
            "swiglu_limit": swiglu_limit,
        },
        {"tp_size": 1, "tp_rank": 0, "dp_size": 1, "dp_rank": 0, "ep_size": 1, "ep_rank": 0},
    )


def test_dense_mlp_dequant_swiglu_gate_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    mlp = DeepseekV3MLP(_tiny_cfg(), torch.device("cpu"))
    monkeypatch.setattr(kernels, "dequant_swiglu_quant", lambda *a, **kw: None, raising=False)

    # CPU tensor is never fused.
    assert not mlp._can_fuse_dequant_swiglu(torch.zeros(4, 32))

    # Fake NPU tensors test the INT32 output-volume (<= 2.5M) and swiglu_limit gates.
    npu_dev = SimpleNamespace(type="npu")
    wide_mlp = DeepseekV3MLP(_tiny_cfg(intermediate_size=12288), torch.device("cpu"))
    assert wide_mlp._can_fuse_dequant_swiglu(SimpleNamespace(device=npu_dev, shape=(1, 32)))
    assert wide_mlp._can_fuse_dequant_swiglu(SimpleNamespace(device=npu_dev, shape=(64, 32)))
    assert not wide_mlp._can_fuse_dequant_swiglu(SimpleNamespace(device=npu_dev, shape=(0, 32)))
    assert not wide_mlp._can_fuse_dequant_swiglu(SimpleNamespace(device=npu_dev, shape=(256, 32)))

    clamped_cfg = _tiny_cfg()
    clamped_cfg.swiglu_limit = 7.0
    clamped = DeepseekV3MLP(clamped_cfg, torch.device("cpu"))
    assert not clamped._can_fuse_dequant_swiglu(SimpleNamespace(device=npu_dev, shape=(4, 32)))


def test_dense_mlp_forward_quantized_dispatches_fused_path(monkeypatch: pytest.MonkeyPatch) -> None:
    mlp = DeepseekV3MLP(_tiny_cfg(), torch.device("cpu"))
    monkeypatch.setattr(mlp, "_can_fuse_dequant_swiglu", lambda x: True)

    acc_mock = MagicMock(return_value=torch.zeros(4, 128, dtype=torch.int32))
    dsq_mock = MagicMock(return_value=(torch.zeros(4, 64, dtype=torch.int8), torch.ones(4, dtype=torch.float32)))
    down_mock = MagicMock(return_value=torch.full((4, 32), 2.5, dtype=torch.bfloat16))
    monkeypatch.setattr(mlp.gate_up_proj, "forward_accumulated", acc_mock)
    monkeypatch.setattr(kernels, "dequant_swiglu_quant", dsq_mock, raising=False)
    monkeypatch.setattr(mlp.down_proj, "forward_quantized", down_mock)

    x_i8 = torch.zeros(4, 32, dtype=torch.int8)
    pt = torch.ones(4, 1, dtype=torch.float32)
    out = mlp.forward_quantized(x_i8, pt)

    acc_mock.assert_called_once_with(x_i8)
    dsq_mock.assert_called_once()
    assert dsq_mock.call_args.args[2].shape == (4,)
    down_mock.assert_called_once()
    torch.testing.assert_close(out, torch.full((4, 32), 2.5, dtype=torch.bfloat16))


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="requires Ascend NPU")
def test_dense_mlp_dequant_swiglu_matches_reference_on_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch_npu

    device = torch.device("npu:0")
    torch.manual_seed(0)
    mlp = DeepseekV3MLP(_tiny_cfg(), device)
    with torch.no_grad():
        mlp.gate_up_proj.weight.random_(-32, 32)
        mlp.gate_up_proj.weight_scale.uniform_(0.005, 0.02)
        mlp.gate_up_proj.weight_offset.zero_()
        mlp.down_proj.weight.random_(-32, 32)
        mlp.down_proj.weight_scale.uniform_(0.005, 0.02)
        mlp.down_proj.weight_offset.zero_()
    mlp.gate_up_proj.weight_scale = torch.nn.Parameter(mlp.gate_up_proj.weight_scale.reshape(-1), requires_grad=False)
    mlp.down_proj.weight_scale = torch.nn.Parameter(mlp.down_proj.weight_scale.reshape(-1), requires_grad=False)
    mlp.gate_up_proj._weight_is_transposed = False
    mlp.down_proj._weight_is_transposed = False

    def _quant_matmul(x, w, transpose2, scale, offset, pertoken_scale, bias, output_dtype):
        w_t = w.t().contiguous() if transpose2 else w
        s = scale.reshape(-1) if scale is not None else None
        return torch_npu.npu_quant_matmul(
            x, w_t, s, offset=offset, pertoken_scale=pertoken_scale, bias=bias, output_dtype=output_dtype
        )

    monkeypatch.setattr(kernels, "dynamic_quant", torch_npu.npu_dynamic_quant, raising=False)
    monkeypatch.setattr(kernels, "quant_matmul", _quant_matmul, raising=False)
    monkeypatch.setattr(kernels, "silu_and_mul", lambda t: torch_npu.npu_swiglu(t, dim=-1), raising=False)
    monkeypatch.setattr(
        kernels,
        "dequant_swiglu_quant",
        lambda v, ws, ps: torch_npu.npu_dequant_swiglu_quant(
            v, weight_scale=ws, activation_scale=ps, activate_left=True, quant_mode=1
        ),
        raising=False,
    )

    x = torch.randn(16, 32, dtype=torch.bfloat16, device=device)
    x_i8, pt = torch_npu.npu_dynamic_quant(x)

    got_fwd = mlp.forward(x)
    got_q = mlp.forward_quantized(x_i8, pt)

    monkeypatch.setattr(mlp, "_can_fuse_dequant_swiglu", lambda _t: False)
    ref_q = mlp.forward_quantized(x_i8, pt)

    cos1 = torch.nn.functional.cosine_similarity(ref_q.float().flatten(), got_q.float().flatten(), dim=0).item()
    cos2 = torch.nn.functional.cosine_similarity(ref_q.float().flatten(), got_fwd.float().flatten(), dim=0).item()
    assert cos1 > 0.999
    assert cos2 > 0.999
