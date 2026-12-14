"""Tests for GLM-5 DSpark fused residual-add RMSNorm across draft layers."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from xllm.python.layers.layernorm import RMSNorm
from xllm.python.models import glm5_dspark


class _LinearSublayer(nn.Module):
    def __init__(self, hidden: int, device: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, *args: object) -> torch.Tensor:
        return self.proj(x)


def _make_stub_layer(layer_id: int, hidden: int, device: torch.device) -> glm5_dspark.Glm5DSparkDecoderLayer:
    layer = object.__new__(glm5_dspark.Glm5DSparkDecoderLayer)
    nn.Module.__init__(layer)
    layer.layer_id = layer_id
    layer.input_layernorm = RMSNorm(hidden, 1e-5, dtype=torch.bfloat16, device=device)
    layer.self_attn = _LinearSublayer(hidden, device, torch.bfloat16)
    layer.post_attention_layernorm = RMSNorm(hidden, 1e-5, dtype=torch.bfloat16, device=device)
    layer.mlp = _LinearSublayer(hidden, device, torch.bfloat16)
    return layer


def _run_parity(device: torch.device, hidden_size: int) -> None:
    torch.manual_seed(42)
    layers = [_make_stub_layer(i, hidden_size, device) for i in range(3)]
    final_norm = RMSNorm(hidden_size, 1e-5, dtype=torch.bfloat16, device=device)

    x = torch.randn(16, hidden_size, dtype=torch.bfloat16, device=device)
    cos = torch.ones(16, 32, dtype=torch.bfloat16, device=device)
    sin = torch.zeros(16, 32, dtype=torch.bfloat16, device=device)

    # Unfused reference path.
    ref = x.clone()
    for layer in layers:
        ref = ref + layer.self_attn(layer.input_layernorm(ref), cos, sin)
        ref = ref + layer.mlp(layer.post_attention_layernorm(ref))
    ref = final_norm(ref)

    # Fused residual-passing path matching Glm5DSparkModel.forward.
    h = x.clone()
    residual = None
    for layer in layers:
        if residual is None:
            residual = h
            normed = layer.input_layernorm(h)
            attn_out = layer.self_attn(normed, cos, sin)
            mlp_in, residual = layer.post_attention_layernorm(attn_out, residual)
            h = layer.mlp(mlp_in)
        else:
            h, residual = layer(h, cos, sin, residual)
    got, _ = final_norm(h, residual)

    cos_sim = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos_sim >= 0.99995
    assert torch.allclose(got, ref, atol=5e-2, rtol=2e-2)

    # Standalone single-layer call without residual remains backward-compatible.
    single_got = layers[0](x.clone(), cos, sin)
    single_ref = x + layers[0].self_attn(layers[0].input_layernorm(x), cos, sin)
    single_ref = single_ref + layers[0].mlp(layers[0].post_attention_layernorm(single_ref))
    assert torch.allclose(single_got, single_ref, atol=5e-2, rtol=2e-2)


def test_glm5_dspark_fused_add_norm_cpu_parity() -> None:
    _run_parity(torch.device("cpu"), hidden_size=64)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_glm5_dspark_fused_add_norm_npu_parity() -> None:
    _run_parity(torch.device("npu:0"), hidden_size=512)
