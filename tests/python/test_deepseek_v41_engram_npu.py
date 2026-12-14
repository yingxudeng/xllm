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
"""Ascend NPU parity tests for fused Triton DeepSeek-V4.1 Engram kernels."""

from __future__ import annotations

import pytest
import torch

from xllm.python.models.deepseek_v41_engram import (
    ENGRAM_STORAGE_INT8,
    Engram,
    EngramEmbedding,
    EngramHashState,
    EngramLayout,
    compute_hash_multipliers,
)
from xllm.python.platform import current_platform
from xllm_kernel.ops.engram import has_engram_ops

pytestmark = pytest.mark.skipif(
    not (current_platform.is_npu() and has_engram_ops()),
    reason="requires Ascend NPU with prepared Triton Engram kernels",
)


def _build_hash_state(device: torch.device, seed: int = 7) -> EngramHashState:
    layout = EngramLayout(
        layer_ids=(1, 14),
        num_embeddings=(8192, 8192),
        max_ngram_size=4,
        n_heads=8,
        head_dim=64,
        vocab_size=64,
        compressed_vocab_size=64,
        pad_token_id=2,
    )
    gen = torch.Generator().manual_seed(seed)
    token_map = torch.randint(0, 64, (128,), generator=gen, dtype=torch.int64)
    multipliers = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, layout.compressed_vocab_size)
    return EngramHashState(layout, token_map, multipliers).to(device)


def test_engram_hash_prefill_and_unit_query_decode_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("npu")
    fused = _build_hash_state(device)
    eager = _build_hash_state(device)

    block_size = 4
    num_blocks = 8
    dummy_swa = torch.zeros(num_blocks, block_size, 1, dtype=torch.bfloat16, device=device)
    fused.ensure_cache(dummy_swa)
    eager.ensure_cache(dummy_swa.clone())
    fused._cache.fill_(-1)
    eager._cache.fill_(-1)

    # 1. Multi-sequence prefill populating ring cache
    prefill_ids = torch.tensor([5, 12, 33, 44, 7, 19, 25, 40, 61], dtype=torch.int64, device=device)
    prefill_pos = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 3], dtype=torch.int64, device=device)
    prefill_qsl = torch.tensor([0, 5, 9], dtype=torch.int32, device=device)
    prefill_dead = torch.tensor([False, False, True, False, False, False, False, False, False], device=device)
    prefill_bt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    prefill_slots = torch.tensor([0, 1, 2, 3, 4, 8, 9, 10, 11], dtype=torch.int32, device=device)

    monkeypatch.setenv("XLLM_NPU_FUSED_ENGRAM", "1")
    out_fused = fused(
        prefill_ids,
        prefill_pos,
        prefill_qsl,
        prefill_dead,
        prefill_slots,
        prefill_bt,
        block_size,
    )
    monkeypatch.setenv("XLLM_NPU_FUSED_ENGRAM", "0")
    out_eager = eager(
        prefill_ids,
        prefill_pos,
        prefill_qsl,
        prefill_dead,
        prefill_slots,
        prefill_bt,
        block_size,
    )
    assert torch.equal(out_fused, out_eager)
    assert torch.equal(fused._cache, eager._cache)

    # 2. Unit-query decode (with both standalone and consecutive MTP-linked tokens)
    dec_ids = torch.tensor([11, 22, 31], dtype=torch.int64, device=device)
    dec_pos = torch.tensor([5, 6, 4], dtype=torch.int64, device=device)
    dec_qsl = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    dec_dead = torch.tensor([False, False, True], device=device)
    dec_bt = torch.tensor([[0, 1], [0, 1], [2, 3]], dtype=torch.int32, device=device)
    dec_slots = torch.tensor([5, 6, 12], dtype=torch.int32, device=device)

    monkeypatch.setenv("XLLM_NPU_FUSED_ENGRAM", "1")
    dec_fused = fused(
        dec_ids,
        dec_pos,
        dec_qsl,
        dec_dead,
        dec_slots,
        dec_bt,
        block_size,
    )
    # Note: for MTP-linked rows (seq0 pos=5,6), eager uses qsl=[0, 2, 3] with 2 requests
    monkeypatch.setenv("XLLM_NPU_FUSED_ENGRAM", "0")
    dec_eager = eager(
        dec_ids,
        dec_pos,
        torch.tensor([0, 2, 3], dtype=torch.int32, device=device),
        dec_dead,
        dec_slots,
        prefill_bt,
        block_size,
    )
    assert torch.equal(dec_fused, dec_eager)
    assert torch.equal(fused._cache, eager._cache)


@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 0), (2, 1)])
def test_engram_int8_lookup_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    tp_rank: int,
) -> None:
    device = torch.device("npu")
    head_sizes = [128, 128, 128, 128, 128, 128]
    embed = EngramEmbedding(
        num_embeddings=sum(head_sizes),
        dim=256,
        head_sizes=head_sizes,
        tp_size=tp_size,
        tp_rank=tp_rank,
        storage=ENGRAM_STORAGE_INT8,
        device=device,
    )
    gen = torch.Generator().manual_seed(17 + tp_rank)
    embed.weight.copy_(torch.randint(-127, 128, embed.weight.shape, generator=gen, dtype=torch.int8))
    embed.weight_scale.copy_(torch.rand(embed.weight_scale.shape, generator=gen, dtype=torch.float32) * 0.05)

    indices = torch.randint(0, sum(head_sizes), (16, len(head_sizes)), generator=gen, dtype=torch.int32).to(device)
    indices[0, 0] = -1  # verify out-of-range index zeroes output cleanly

    monkeypatch.setenv("XLLM_NPU_FUSED_ENGRAM", "1")
    fused = embed._local_block(indices)
    monkeypatch.setenv("XLLM_NPU_FUSED_ENGRAM", "0")
    eager = embed._local_block(indices)
    assert torch.equal(fused, eager)


@pytest.mark.parametrize("use_quarot", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_engram_gate_fused_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
    use_quarot: bool,
    dtype: torch.dtype,
) -> None:
    device = torch.device("npu")
    layout = EngramLayout(
        layer_ids=(1,),
        num_embeddings=(2048,),
        max_ngram_size=3,
        n_heads=4,
        head_dim=64,
        vocab_size=64,
        compressed_vocab_size=32,
        pad_token_id=0,
    )
    hidden_size, hc_mult = 256, 4
    gen = torch.Generator().manual_seed(29)
    unrotate = torch.randn(hidden_size, hidden_size, generator=gen, dtype=torch.float32).to(device) * 0.05 if use_quarot else None
    eng = Engram(
        layout=layout,
        layer_hash_index=0,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        rms_norm_eps=1e-6,
        tp_size=1,
        tp_rank=0,
        dtype=dtype,
        device=device,
        storage=ENGRAM_STORAGE_INT8,
        gate_unrotate=unrotate,
    )
    with torch.no_grad():
        eng.embed_tokens.weight.copy_(torch.randint(-64, 64, eng.embed_tokens.weight.shape, generator=gen, dtype=torch.int8))
        eng.embed_tokens.weight_scale.copy_(torch.rand(eng.embed_tokens.weight_scale.shape, generator=gen, dtype=torch.float32) * 0.02)
        eng.wkv.weight.copy_(torch.randn(eng.wkv.weight.shape, generator=gen).to(dtype) * 0.02)
        eng.q_weight.copy_(torch.randn(eng.q_weight.shape, generator=gen).to(dtype) * 0.1 + 1.0)
        eng.k_weight.copy_(torch.randn(eng.k_weight.shape, generator=gen).to(dtype) * 0.1 + 1.0)

    hidden = torch.randn(12, hc_mult, hidden_size, generator=gen).to(dtype=dtype, device=device)
    hash_ids = torch.randint(0, 2048, (12, layout.n_hash_cols), generator=gen, dtype=torch.int32).to(device)
    mask = torch.tensor([True, False] * 6, device=device)

    monkeypatch.setenv("XLLM_NPU_FUSED_ENGRAM", "1")
    eng._staged_rows = None
    out_fused = eng(hidden, hash_ids, token_mask=mask)
    monkeypatch.setenv("XLLM_NPU_FUSED_ENGRAM", "0")
    eng._staged_rows = None
    out_eager = eng(hidden, hash_ids, token_mask=mask)

    atol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(out_fused, out_eager, atol=atol, rtol=1e-2)
