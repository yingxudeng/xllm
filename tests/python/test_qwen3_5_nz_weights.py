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

"""Unit and real-NPU tests for Qwen3.5 fractal-NZ projection weight packing."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from xllm.python.layers.npu.flash_comm1 import FlashComm1GatedMLP
from xllm.python.layers.npu.qwen3_5.attention import NpuQwen3_5Attention
from xllm.python.layers.npu.qwen3_5.decoder_layer import NpuQwen3_5DecoderLayer


def _npu_ready() -> bool:
    try:
        return torch.npu.is_available()
    except Exception:  # noqa: BLE001
        return False


def test_qwen3_5_layer_prepare_weights_nz_dispatches_expected_projections() -> None:
    """Verify full-attention and dense-MLP hooks pack all expected weights."""
    packed: list[torch.Tensor] = []

    def _record_pack(weight: torch.Tensor) -> torch.Tensor:
        packed.append(weight)
        return weight

    attn = NpuQwen3_5Attention.__new__(NpuQwen3_5Attention)
    torch.nn.Module.__init__(attn)
    attn.qkv_proj = SimpleNamespace(weight=SimpleNamespace(data=torch.zeros(16, 8)))
    attn.o_proj = SimpleNamespace(weight=SimpleNamespace(data=torch.zeros(8, 8)))

    mlp = FlashComm1GatedMLP.__new__(FlashComm1GatedMLP)
    torch.nn.Module.__init__(mlp)
    mlp.gate_up_proj = SimpleNamespace(weight=SimpleNamespace(data=torch.zeros(32, 8)))
    mlp.down_proj = SimpleNamespace(weight=SimpleNamespace(data=torch.zeros(8, 16)))

    layer = NpuQwen3_5DecoderLayer.__new__(NpuQwen3_5DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.layer_type = "full_attention"
    layer.self_attn = attn
    layer.mlp = mlp

    with (
        patch(
            "xllm.python.layers.npu.qwen3_5.attention.kernels.prepare_weights_nz", side_effect=_record_pack, create=True
        ),
        patch("xllm.python.layers.npu.flash_comm1.kernels.prepare_weights_nz", side_effect=_record_pack, create=True),
    ):
        layer.prepare_weights_nz()

    assert len(packed) == 4
    assert packed[0] is attn.qkv_proj.weight.data
    assert packed[1] is attn.o_proj.weight.data
    assert packed[2] is mlp.gate_up_proj.weight.data
    assert packed[3] is mlp.down_proj.weight.data


def test_qwen3_5_linear_attention_layer_skips_attention_nz_hook() -> None:
    """Linear-attention layers pack only their MLP without touching self_attn."""
    packed: list[torch.Tensor] = []

    mlp = FlashComm1GatedMLP.__new__(FlashComm1GatedMLP)
    torch.nn.Module.__init__(mlp)
    mlp.gate_up_proj = SimpleNamespace(weight=SimpleNamespace(data=torch.zeros(32, 8)))
    mlp.down_proj = SimpleNamespace(weight=SimpleNamespace(data=torch.zeros(8, 16)))

    layer = NpuQwen3_5DecoderLayer.__new__(NpuQwen3_5DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.layer_type = "linear_attention"
    layer.mlp = mlp

    with patch(
        "xllm.python.layers.npu.flash_comm1.kernels.prepare_weights_nz",
        side_effect=lambda w: packed.append(w) or w,
        create=True,
    ):
        layer.prepare_weights_nz()

    assert len(packed) == 2


@pytest.mark.skipif(not _npu_ready(), reason="Ascend NPU is unavailable")
def test_npu_prepare_weights_nz_idempotent_singleton_and_linear_parity() -> None:
    """Verify real Ascend NPU FRACTAL_NZ casting, idempotency, and matmul parity."""
    import torch_npu

    from xllm.python.kernels_npu.linear import prepare_weights_nz
    from xllm.python.kernels_npu.weight_layout import FRACTAL_NZ_FORMAT

    device = torch.device("npu:0")
    torch.manual_seed(2026)

    # Singleton matrices (min(N, K) <= 1) must stay ND so aclnnMatmulWeightNz never rejects them.
    singleton = torch.randn(1, 64, dtype=torch.bfloat16, device=device)
    assert prepare_weights_nz(singleton) is singleton

    # Regular BF16 projection packs to FRACTAL_NZ, is idempotent, and matches ND output.
    w_nd = torch.randn(256, 128, dtype=torch.bfloat16, device=device) * 0.05
    w_nz = prepare_weights_nz(w_nd.clone())
    assert torch_npu.get_npu_format(w_nz) == FRACTAL_NZ_FORMAT
    assert prepare_weights_nz(w_nz) is w_nz

    x = torch.randn(16, 128, dtype=torch.bfloat16, device=device)
    ref = F.linear(x, w_nd)
    out = F.linear(x, w_nz)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), ref.cpu(), atol=1e-2, rtol=1e-2)
