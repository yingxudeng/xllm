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
"""Parity tests for fused post-MLP residual add + final RMSNorm in GLM-5.3 MTP."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python.layers.layernorm import RMSNorm
from xllm.python.models.glm5_next_mtp import Glm5NextMtpDecoderLayer


class _StubAttn(nn.Module):
    def forward(self, hidden: torch.Tensor, position_ids: torch.Tensor, attention_mask: torch.Tensor):
        return hidden * 0.5, None


class _StubMlp(nn.Module):
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden * 0.25


def _make_stub_layer(hidden_size: int, dtype: torch.dtype, device: torch.device) -> Glm5NextMtpDecoderLayer:
    layer = Glm5NextMtpDecoderLayer.__new__(Glm5NextMtpDecoderLayer)
    nn.Module.__init__(layer)
    layer.input_layernorm = RMSNorm(hidden_size, 1e-5, dtype, device)
    layer.post_attention_layernorm = RMSNorm(hidden_size, 1e-5, dtype, device)
    layer.self_attn = _StubAttn()
    layer.mlp = _StubMlp()
    return layer


def test_mtp_decoder_layer_return_residual_cpu_parity() -> None:
    torch.manual_seed(0)
    layer = _make_stub_layer(32, torch.float32, torch.device("cpu"))
    norm = RMSNorm(32, 1e-5, torch.float32, torch.device("cpu"))
    x = torch.randn(1, 8, 32)
    pos = torch.arange(8).unsqueeze(0)
    mask = torch.ones(1, 8, dtype=torch.bool)

    unfused = norm(layer(x, pos, mask))
    h, res = layer(x, pos, mask, return_residual=True)
    fused, _ = norm(h, res)
    assert torch.allclose(fused, unfused, atol=1e-6, rtol=1e-6)


def test_mtp_decoder_layer_fused_final_norm_npu_parity() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    device = torch.device("npu")
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        layer = _make_stub_layer(6144, dtype, device)
        norm = RMSNorm(6144, 1e-5, dtype, device)
        for seq_len in (1, 8, 64, 512):
            x = torch.randn(1, seq_len, 6144, device=device, dtype=dtype)
            pos = torch.arange(seq_len, device=device).unsqueeze(0)
            mask = torch.ones(1, seq_len, dtype=torch.bool, device=device)
            unfused = norm(layer(x, pos, mask))
            h, res = layer(x, pos, mask, return_residual=True)
            fused, _ = norm(h, res)
            cos = F.cosine_similarity(fused.float().flatten(), unfused.float().flatten(), dim=0).item()
            assert cos > 0.99995, f"dtype={dtype} T={seq_len} cos={cos}"
