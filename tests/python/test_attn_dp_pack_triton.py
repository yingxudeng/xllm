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

"""Unit tests for Ascend Triton C3 attention-DP packing kernels."""

from __future__ import annotations

import pytest
import torch

from xllm.python.kernels_npu.triton.attn_dp_pack import (
    triton_pack_attention_latent_dp_tp,
    triton_pack_quantized_value_dp_tp,
)


def _reference_pack_qval(
    qval: torch.Tensor, scale: torch.Tensor, dp_size: int, padded_tokens: int, shard_features: int
) -> torch.Tensor:
    local_tokens, features = qval.shape
    padded_value = qval.new_zeros((padded_tokens, features))
    padded_value[:local_tokens].copy_(qval)
    padded_scale = scale.new_ones((padded_tokens,))
    padded_scale[:local_tokens].copy_(scale)
    scale_bytes = padded_scale.contiguous().view(torch.uint8).reshape(padded_tokens, 4)
    packed = torch.empty((dp_size * padded_tokens, shard_features + 4), dtype=torch.uint8, device=qval.device)
    for shard in range(dp_size):
        target = packed.narrow(0, shard * padded_tokens, padded_tokens)
        feature_slice = padded_value.narrow(1, shard * shard_features, shard_features)
        target[:, :shard_features].copy_(feature_slice.view(torch.uint8))
        target[:, shard_features:].copy_(scale_bytes)
    return packed


def _reference_pack_latent(
    attn: torch.Tensor, dp_size: int, padded_tokens: int, local_heads: int, kv_lora_rank: int
) -> torch.Tensor:
    local_tokens = attn.shape[0]
    padded = attn.new_zeros((padded_tokens, dp_size * local_heads, kv_lora_rank))
    padded[:local_tokens].copy_(attn)
    return (
        padded.reshape(padded_tokens, dp_size, local_heads, kv_lora_rank)
        .permute(1, 0, 2, 3)
        .reshape(dp_size * padded_tokens, local_heads, kv_lora_rank)
        .contiguous()
    )


def test_triton_attn_dp_pack_cpu_returns_none() -> None:
    qval = torch.randint(-128, 127, (4, 64), dtype=torch.int8)
    scale = torch.randn(4, dtype=torch.float32)
    assert triton_pack_quantized_value_dp_tp(qval, scale, dp_size=2, padded_tokens=6, shard_features=32) is None
    attn = torch.randn(4, 16, 64, dtype=torch.bfloat16)
    assert triton_pack_attention_latent_dp_tp(attn, dp_size=2, padded_tokens=6, local_heads=8, kv_lora_rank=64) is None


def test_triton_attn_dp_pack_npu_bit_exact_and_graph() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU not available")

    device = torch.device("npu:0")

    # Unsupported alignment / dp_size=1 returns None cleanly.
    q_odd = torch.randint(-128, 127, (2, 12), dtype=torch.int8, device=device)
    s_odd = torch.randn(2, dtype=torch.float32, device=device)
    assert triton_pack_quantized_value_dp_tp(q_odd, s_odd, dp_size=2, padded_tokens=4, shard_features=6) is None
    assert triton_pack_quantized_value_dp_tp(q_odd, s_odd, dp_size=1, padded_tokens=4, shard_features=12) is None

    for dp_size in (2, 4, 8):
        for shard_features in (128, 2048, 4096):
            for local_tokens, padded_tokens in ((1, 1), (1, 4), (5, 8), (37, 64)):
                qval = torch.randint(
                    -128, 127, (local_tokens, dp_size * shard_features), dtype=torch.int8, device=device
                )
                scale = torch.randn(local_tokens, dtype=torch.float32, device=device)
                got = triton_pack_quantized_value_dp_tp(qval, scale, dp_size, padded_tokens, shard_features)
                assert got is not None
                ref = _reference_pack_qval(qval, scale, dp_size, padded_tokens, shard_features)
                assert torch.equal(got, ref)

    # Small Eager attention_latent returns None; NPUGraph capture runs Triton bit-exact.
    small_attn = torch.randn(5, 8 * 16, 512, dtype=torch.bfloat16, device=device)
    assert triton_pack_attention_latent_dp_tp(small_attn, 8, 8, 16, 512) is None

    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        static_attn = torch.randn(5, 8 * 16, 512, dtype=dtype, device=device)
        out_holder: list[torch.Tensor] = []
        # Warm up on eager stream inside capture? Capture directly; graph compiles/records cleanly.
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            packed = triton_pack_attention_latent_dp_tp(static_attn, 8, 8, 16, 512)
            assert packed is not None
            out_holder.append(packed)
        g.replay()
        torch.npu.synchronize()
        ref = _reference_pack_latent(static_attn, 8, 8, 16, 512)
        assert torch.equal(out_holder[0], ref)
        # Update static input and replay to verify live graph update.
        static_attn.normal_()
        g.replay()
        torch.npu.synchronize()
        assert torch.equal(out_holder[0], _reference_pack_latent(static_attn, 8, 8, 16, 512))
        del g
        torch.npu.synchronize()

    # Large Eager attention_latent (>16 MB) executes Triton directly bit-exact.
    big_attn = torch.randn(256, 8 * 16, 512, dtype=torch.bfloat16, device=device)
    got_big = triton_pack_attention_latent_dp_tp(big_attn, 8, 300, 16, 512)
    assert got_big is not None
    assert torch.equal(got_big, _reference_pack_latent(big_attn, 8, 300, 16, 512))
