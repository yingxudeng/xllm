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

"""Unit tests for the NPU Triton fused Engram lookback + rolling XOR hash kernels."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xllm.python.model_executor.forward_context import ForwardContext, forward_context
from xllm.python.models.deepseek_v41_engram import EngramHashState, EngramLayout


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401

        return torch.npu.is_available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")


def _make_states(
    *,
    layer_ids: tuple[int, ...] = (1, 15),
    max_ngram: int = 3,
    n_heads: int = 8,
    vocab: int = 4096,
    comp_vocab: int = 1024,
    pad_token_id: int = 2,
    seed: int = 123,
) -> tuple[EngramHashState, EngramHashState]:
    gen = torch.Generator().manual_seed(seed)
    layout = EngramLayout(
        layer_ids=layer_ids,
        num_embeddings=tuple(200000 for _ in layer_ids),
        max_ngram_size=max_ngram,
        n_heads=n_heads,
        head_dim=128,
        vocab_size=vocab,
        compressed_vocab_size=comp_vocab,
        pad_token_id=pad_token_id,
    )
    token_map = torch.randint(0, comp_vocab, (vocab,), dtype=torch.int32, generator=gen)
    multipliers = torch.randint(1, 1000003, (len(layer_ids), max_ngram), dtype=torch.int64, generator=gen)
    cpu_state = EngramHashState(layout, token_map.clone(), multipliers.clone())
    npu_state = EngramHashState(layout, token_map.clone(), multipliers.clone()).to("npu")
    return cpu_state, npu_state


@pytest.mark.parametrize(
    ("seq_lens", "start_positions", "with_cache", "max_ngram"),
    [
        ([1], [0], False, 3),
        ([1], [120], True, 3),
        ([1, 1, 1, 1, 1, 1], [0, 1, 2, 127, 128, 255], True, 3),
        ([4, 0, 5, 1, 12], [0, 0, 126, 2, 300], True, 3),
        ([64, 128, 33], [0, 125, 250], True, 3),
        ([16, 24], [1, 130], True, 4),
    ],
)
def test_engram_hash_lookback_triton_matches_cpu(
    seq_lens: list[int],
    start_positions: list[int],
    with_cache: bool,
    max_ngram: int,
) -> None:
    cpu_state, npu_state = _make_states(max_ngram=max_ngram)
    gen = torch.Generator().manual_seed(sum(seq_lens) + max_ngram)
    num_tokens = sum(seq_lens)
    qsl = torch.tensor([0] + list(torch.cumsum(torch.tensor(seq_lens), 0).tolist()), dtype=torch.int32)
    pos_parts = [torch.arange(s, s + length, dtype=torch.int64) for s, length in zip(start_positions, seq_lens)]
    positions = torch.cat(pos_parts) if pos_parts else torch.empty(0, dtype=torch.int64)
    input_ids = torch.randint(-2, 4100, (num_tokens,), dtype=torch.int64, generator=gen)
    dead_mask = torch.rand((num_tokens,), generator=gen) < 0.2

    swa_block_size = 64
    num_blocks = 16
    if with_cache:
        cache_init = torch.randint(0, 1024, (num_blocks * swa_block_size,), dtype=torch.int32, generator=gen)
        cpu_state._cache = cache_init.clone()
        npu_state._cache = cache_init.to("npu")
        block_table = torch.randint(0, num_blocks, (len(seq_lens), 4), dtype=torch.int32, generator=gen)
        slots = torch.randint(-1, num_blocks * swa_block_size, (num_tokens,), dtype=torch.int32, generator=gen)
    else:
        block_table = None
        slots = None

    ref = cpu_state.forward(input_ids, positions, qsl, dead_mask, slots, block_table, swa_block_size)
    out = npu_state.forward(
        input_ids.to("npu"),
        positions.to("npu"),
        qsl.to("npu"),
        dead_mask.to("npu"),
        slots.to("npu") if slots is not None else None,
        block_table.to("npu") if block_table is not None else None,
        swa_block_size,
    )
    torch.npu.synchronize()
    assert torch.equal(out.cpu(), ref)
    if with_cache:
        assert torch.equal(npu_state._cache.cpu(), cpu_state._cache)


def test_engram_hash_lookback_triton_acl_graph_capture_replay() -> None:
    cpu_state, npu_state = _make_states(seed=99)
    gen = torch.Generator().manual_seed(99)
    batch, q_len = 8, 4
    num_tokens = batch * q_len
    swa_block_size = 64
    num_blocks = 16
    cache_init = torch.randint(0, 1024, (num_blocks * swa_block_size,), dtype=torch.int32, generator=gen)
    cpu_state._cache = cache_init.clone()
    npu_state._cache = cache_init.to("npu")

    input_ids = torch.randint(0, 4096, (num_tokens,), dtype=torch.int64, generator=gen)
    positions = torch.cat([torch.arange(125, 125 + q_len, dtype=torch.int64) for _ in range(batch)])
    qsl = torch.arange(0, batch + 1, dtype=torch.int32) * q_len
    dead_mask = torch.rand((num_tokens,), generator=gen) < 0.15
    block_table = torch.arange(batch * 4, dtype=torch.int32).view(batch, 4) % num_blocks
    slots = torch.arange(1, num_tokens + 1, dtype=torch.int32)
    slots[-1] = -1

    ref = cpu_state.forward(input_ids, positions, qsl, dead_mask, slots, block_table, swa_block_size)

    ids_d = input_ids.to("npu")
    pos_d = positions.to("npu")
    qsl_d = qsl.to("npu")
    dead_d = dead_mask.to("npu")
    bt_d = block_table.to("npu")
    slots_d = slots.to("npu")
    out_buf = torch.empty((num_tokens, 2, 16), dtype=torch.int32, device="npu")

    ctx = ForwardContext(None, torch.device("npu"), None, [], execution_state=SimpleNamespace())
    with forward_context(ctx):
        # Warmup before capture
        out_buf.copy_(npu_state.forward(ids_d, pos_d, qsl_d, dead_d, slots_d, bt_d, swa_block_size))
        torch.npu.synchronize()
        npu_state._cache.copy_(cache_init.to("npu"))
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            out_buf.copy_(npu_state.forward(ids_d, pos_d, qsl_d, dead_d, slots_d, bt_d, swa_block_size))
    torch.npu.synchronize()
    npu_state._cache.copy_(cache_init.to("npu"))
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(out_buf.cpu(), ref)
    assert torch.equal(npu_state._cache.cpu(), cpu_state._cache)
    del g
    torch.npu.empty_cache()
