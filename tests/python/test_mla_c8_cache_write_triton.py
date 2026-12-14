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

"""Unit tests for fused Ascend Triton write_mla_c8_kv_cache."""

from __future__ import annotations

import pytest
import torch


def test_triton_write_mla_c8_cpu_returns_false() -> None:
    try:
        from xllm.python.kernels_npu.triton.mla_c8_cache_write import triton_write_mla_c8_kv_cache
    except ImportError:
        pytest.skip("triton not available")

    slots = torch.tensor([0, 1], dtype=torch.int64)
    latent = torch.randn(2, 512, dtype=torch.bfloat16)
    rope = torch.randn(2, 64, dtype=torch.bfloat16)
    cache = torch.zeros(8, 656, dtype=torch.int8)
    assert triton_write_mla_c8_kv_cache(slots, latent, rope, cache) is False


def test_triton_write_mla_c8_npu_accuracy_and_graph() -> None:
    try:
        import torch_npu  # noqa: F401

        from xllm.python.kernels_npu.triton.mla_c8_cache_write import triton_write_mla_c8_kv_cache
    except ImportError:
        pytest.skip("torch_npu or triton not available")
    if not torch.npu.is_available():
        pytest.skip("NPU not available")

    device = torch.device("npu:0")
    num_slots = 512
    kv_lora = 512
    rope_dim = 64
    row_bytes = kv_lora + 2 * rope_dim + 4 * (kv_lora // 128)

    for num_tokens, slot_dtype in ((1, torch.int64), (17, torch.int32), (256, torch.int64)):
        latent = torch.randn((num_tokens, kv_lora), dtype=torch.bfloat16, device=device)
        latent[0, :128] = 0.0  # all-zero quantization tile edge case
        rope = torch.randn((num_tokens, rope_dim), dtype=torch.bfloat16, device=device)
        slots = torch.randperm(num_slots, dtype=slot_dtype, device=device)[:num_tokens]

        cache_ref = torch.zeros((num_slots, row_bytes), dtype=torch.int8, device=device)
        nope_ref, scales_ref = torch.ops.npu.npu_dynamic_block_quant(
            latent.view(-1, 1, kv_lora),
            dst_type=torch.int8,
            row_block_size=1,
            col_block_size=128,
        )
        packed_ref = torch.cat(
            (
                nope_ref.reshape(num_tokens, kv_lora),
                rope.reshape(num_tokens, rope_dim).view(torch.int8),
                scales_ref.reshape(num_tokens, -1).view(torch.int8),
            ),
            dim=-1,
        )
        torch.ops.npu.npu_scatter_nd_update_(cache_ref, slots.reshape(-1, 1).to(torch.int32), packed_ref)

        cache_got = torch.zeros((num_slots, row_bytes), dtype=torch.int8, device=device)
        assert triton_write_mla_c8_kv_cache(slots, latent, rope, cache_got) is True

        ref_rows = cache_ref.index_select(0, slots.to(torch.int64))
        got_rows = cache_got.index_select(0, slots.to(torch.int64))
        # RoPE bytes are bit-exact; scales and dequantized values match within 1 LSB.
        assert torch.equal(got_rows[:, kv_lora : kv_lora + 2 * rope_dim], ref_rows[:, kv_lora : kv_lora + 2 * rope_dim])
        s_ref = ref_rows[:, kv_lora + 2 * rope_dim :].contiguous().view(torch.float32)
        s_got = got_rows[:, kv_lora + 2 * rope_dim :].contiguous().view(torch.float32)
        torch.testing.assert_close(s_got, s_ref, atol=1e-6, rtol=1e-5)
        assert (got_rows[:, :kv_lora].int() - ref_rows[:, :kv_lora].int()).abs().max().item() <= 1
        dq_ref = (ref_rows[:, :kv_lora].float().view(num_tokens, 4, 128) * s_ref.unsqueeze(-1)).reshape(-1)
        dq_got = (got_rows[:, :kv_lora].float().view(num_tokens, 4, 128) * s_got.unsqueeze(-1)).reshape(-1)
        cos = torch.nn.functional.cosine_similarity(dq_ref.unsqueeze(0), dq_got.unsqueeze(0)).item()
        assert cos > 0.99999

    # Negative slot sentinel is ignored without touching cache.
    cache_sent = torch.full((8, row_bytes), 7, dtype=torch.int8, device=device)
    slots_sent = torch.tensor([-1, 3], dtype=torch.int32, device=device)
    lat_sent = torch.randn((2, kv_lora), dtype=torch.bfloat16, device=device)
    rope_sent = torch.randn((2, rope_dim), dtype=torch.bfloat16, device=device)
    assert triton_write_mla_c8_kv_cache(slots_sent, lat_sent, rope_sent, cache_sent) is True
    assert torch.all(cache_sent[0] == 7)
    assert torch.equal(cache_sent[3, kv_lora : kv_lora + 2 * rope_dim], rope_sent[1].view(torch.int8))

    # Real NPUGraph capture & replay.
    g_slots = torch.tensor([2, 5, 9, 12], dtype=torch.int32, device=device)
    g_lat = torch.randn((4, kv_lora), dtype=torch.bfloat16, device=device)
    g_rope = torch.randn((4, rope_dim), dtype=torch.bfloat16, device=device)
    g_cache = torch.zeros((32, row_bytes), dtype=torch.int8, device=device)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        assert triton_write_mla_c8_kv_cache(g_slots, g_lat, g_rope, g_cache) is True
    torch.npu.synchronize()
    g_slots.copy_(torch.tensor([1, 4, 8, 15], dtype=torch.int32, device=device))
    g_rope.copy_(torch.randn((4, rope_dim), dtype=torch.bfloat16, device=device))
    g.replay()
    torch.npu.synchronize()
    for i, s in enumerate([1, 4, 8, 15]):
        assert torch.equal(g_cache[s, kv_lora : kv_lora + 2 * rope_dim], g_rope[i].view(torch.int8))
    del g

    # Threshold guard: >1024 tokens returns False cleanly to keep native path.
    big_lat = torch.empty((1025, kv_lora), dtype=torch.bfloat16, device=device)
    big_rope = torch.empty((1025, rope_dim), dtype=torch.bfloat16, device=device)
    big_slots = torch.arange(1025, dtype=torch.int32, device=device)
    big_cache = torch.empty((1025, row_bytes), dtype=torch.int8, device=device)
    assert triton_write_mla_c8_kv_cache(big_slots, big_lat, big_rope, big_cache) is False
