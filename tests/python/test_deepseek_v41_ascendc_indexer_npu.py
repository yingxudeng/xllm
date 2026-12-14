# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xllm.python.attention.backend import LayerCache
from xllm.python.attention.csa2_attention import (
    Csa2AttentionBackend,
    Csa2LayerContext,
    CSA2SharedRuntime,
    _quantize_indexer_rows_int8,
    _rebase_qli_picks,
)
from xllm.python.attention.dsa_metadata import DsaMetadata
from xllm.python.platform import current_platform


def _is_ascend_a3() -> bool:
    return current_platform.is_npu() and torch.npu.get_device_name().startswith("Ascend910_93")


def test_quantize_indexer_rows_int8_and_rebase_contract() -> None:
    x = torch.randn(4, 32, 128, dtype=torch.bfloat16)
    x[0] = 0
    q, s = _quantize_indexer_rows_int8(x)
    assert q.dtype == torch.int8
    assert s.dtype == torch.float16
    assert q.shape == (4, 32, 128)
    assert s.shape == (4, 32)
    assert not q[0].any()

    picks = torch.tensor([[5, 1, 99, -1, 3], [0, 2, -1, -1, 1]], dtype=torch.int32)
    visible = torch.tensor([[10], [2]], dtype=torch.int64)
    rebased = _rebase_qli_picks(picks, visible, offset=129)
    assert rebased.tolist() == [[130, 132, 134, -1, -1], [129, 130, -1, -1, -1]]


class _FakeIndexerLayer:
    def __init__(self, layer_id: int, q_idx: torch.Tensor, weights: torch.Tensor) -> None:
        self.layer_id = layer_id
        self._q_idx = q_idx
        self._weights = weights
        self.indexer = SimpleNamespace(owns_k=False)

    def indexer_query(self, _qr: torch.Tensor) -> torch.Tensor:
        return self._q_idx

    def indexer_weights(self, _x: torch.Tensor) -> torch.Tensor:
        return self._weights


def _make_backend(
    device: torch.device,
    *,
    ratios: list[int],
    kv_sources: list[int],
    idx_sources: list[int],
    cand_source: int,
    topk: int = 512,
    cand_blocks: int = 128,
    cand_block_size: int = 8,
) -> Csa2AttentionBackend:
    return Csa2AttentionBackend(
        compress_ratios=ratios,
        sliding_window=128,
        n_layers=len(ratios),
        num_heads=32,
        index_topk=topk,
        index_n_heads=32,
        index_head_dim=128,
        rope_head_dim=64,
        device=device,
        dtype=torch.bfloat16,
        kv_source_layer_ids=kv_sources,
        index_source_layer_ids=idx_sources,
        candidate_source_layer_id=cand_source,
        candidate_topk_blocks=cand_blocks,
        candidate_block_size=cand_block_size,
    )


def _identity_cos_sin(max_pos: int, device: torch.device) -> torch.Tensor:
    half = 32
    cos = torch.ones((max_pos, half), dtype=torch.float32, device=device)
    sin = torch.zeros((max_pos, half), dtype=torch.float32, device=device)
    return torch.cat((cos, sin), dim=-1)


@pytest.mark.skipif(not _is_ascend_a3(), reason="requires Ascend 910 A3")
@pytest.mark.parametrize("ratio", [1, 2])
def test_csa2_ascendc_v3_indexer_decode_matches_eager_high_recall(ratio: int, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    batch, ctx_len, topk, page_size = 4, 2048, 512, 128
    cap = ctx_len // ratio
    pages_per_seq = (cap + page_size - 1) // page_size
    total_pages = batch * pages_per_seq + 2

    backend = _make_backend(
        device,
        ratios=[ratio, ratio],
        kv_sources=[0],
        idx_sources=[0, 1],
        cand_source=0 if ratio == 1 else -1,
        topk=topk,
    )

    gen = torch.Generator(device="cpu").manual_seed(41 + ratio)
    k_bf16 = torch.randn((total_pages, page_size, 1, 128), generator=gen, dtype=torch.bfloat16).to(device)
    k_int8, k_scale = _quantize_indexer_rows_int8(k_bf16)
    q_idx = torch.randn((batch, 32, 128), generator=gen, dtype=torch.bfloat16).to(device)
    weights = torch.rand((batch, 32), generator=gen, dtype=torch.bfloat16).to(device)
    block_table = torch.arange(batch * pages_per_seq, dtype=torch.int32, device=device).view(batch, pages_per_seq)
    ctx_lens = torch.tensor([ctx_len, ctx_len - 256, ctx_len - 512, ctx_len], dtype=torch.int32, device=device)
    positions = ctx_lens - 1
    ctx = Csa2LayerContext(
        x=torch.empty((batch, 16), dtype=torch.bfloat16, device=device),
        qr=torch.empty((batch, 16), dtype=torch.bfloat16, device=device),
        positions=positions,
        cos_sin_cache=_identity_cos_sin(ctx_len + 16, device),
    )
    layer0 = _FakeIndexerLayer(0, q_idx, weights)
    layer1 = _FakeIndexerLayer(1, q_idx, weights)

    # Eager BF16 reference
    monkeypatch.setenv("XLLM_V41_ASCENDC_INDEXER", "0")
    shared_ref = CSA2SharedRuntime(
        index_cache=k_bf16.squeeze(2),
        index_block_table=block_table,
        compress_ratio=ratio,
    )
    ref0 = backend._run_indexer(layer0, ctx, None, [1] * batch, ctx_lens, shared_ref)
    ref1 = backend._run_indexer(layer1, ctx, None, [1] * batch, ctx_lens, shared_ref) if ratio == 1 else None

    # AscendC V3 INT8 fast path
    monkeypatch.setenv("XLLM_V41_ASCENDC_INDEXER", "1")
    shared_v3 = CSA2SharedRuntime(
        index_cache=k_int8,
        index_scale=k_scale,
        index_block_table=block_table,
        compress_ratio=ratio,
    )
    out0 = backend._run_indexer(layer0, ctx, None, [1] * batch, ctx_lens, shared_v3)
    assert out0 is not None and ref0 is not None
    assert out0.shape == ref0.shape == (batch, 1, topk)

    for seq in range(batch):
        r_set = set(ref0[seq, 0].cpu().tolist()) - {-1}
        o_set = set(out0[seq, 0].cpu().tolist()) - {-1}
        assert len(r_set & o_set) / len(r_set) >= 0.98
        valid = [v for v in out0[seq, 0].cpu().tolist() if v >= 0]
        assert valid == sorted(valid)

    # Verify consumer layer (candidate_mode=2) for ratio=1
    if ratio == 1:
        assert shared_v3.candidate_blocks is not None
        assert shared_v3.candidate_block_lengths is not None
        out1 = backend._run_indexer(layer1, ctx, None, [1] * batch, ctx_lens, shared_v3)
        assert out1 is not None and out1.shape == (batch, 1, topk)
        assert ref1 is not None
        for seq in range(batch):
            r_set = set(ref1[seq, 0].cpu().tolist()) - {-1}
            o_set = set(out1[seq, 0].cpu().tolist()) - {-1}
            assert len(r_set & o_set) / len(r_set) >= 0.95
            valid = [v for v in out1[seq, 0].cpu().tolist() if v >= 0]
            assert valid == sorted(valid)


@pytest.mark.skipif(not _is_ascend_a3(), reason="requires Ascend 910 A3")
def test_csa2_ascendc_v3_indexer_prefill_variable_length_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    q_lens = [32, 16]
    ctx_lens_list = [1024, 768]
    total_q = sum(q_lens)
    topk, page_size = 512, 128
    pages_per_seq = 8
    total_pages = len(q_lens) * pages_per_seq

    backend = _make_backend(
        device,
        ratios=[1],
        kv_sources=[0],
        idx_sources=[0],
        cand_source=0,
        topk=topk,
    )

    gen = torch.Generator(device="cpu").manual_seed(99)
    k_bf16 = torch.randn((total_pages, page_size, 1, 128), generator=gen, dtype=torch.bfloat16).to(device)
    k_int8, k_scale = _quantize_indexer_rows_int8(k_bf16)
    q_idx = torch.randn((total_q, 32, 128), generator=gen, dtype=torch.bfloat16).to(device)
    weights = torch.rand((total_q, 32), generator=gen, dtype=torch.bfloat16).to(device)
    block_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(len(q_lens), pages_per_seq)
    ctx_lens = torch.tensor(ctx_lens_list, dtype=torch.int32, device=device)
    pos = torch.cat(
        [torch.arange(c - ql, c, dtype=torch.int32, device=device) for c, ql in zip(ctx_lens_list, q_lens, strict=True)]
    )
    ctx = Csa2LayerContext(
        x=torch.empty((total_q, 16), dtype=torch.bfloat16, device=device),
        qr=torch.empty((total_q, 16), dtype=torch.bfloat16, device=device),
        positions=pos,
        cos_sin_cache=_identity_cos_sin(1200, device),
    )
    layer = _FakeIndexerLayer(0, q_idx, weights)

    monkeypatch.setenv("XLLM_V41_ASCENDC_INDEXER", "0")
    ref = backend._run_indexer(
        layer,
        ctx,
        None,
        q_lens,
        ctx_lens,
        CSA2SharedRuntime(index_cache=k_bf16.squeeze(2), index_block_table=block_table, compress_ratio=1),
    )
    monkeypatch.setenv("XLLM_V41_ASCENDC_INDEXER", "1")
    out = backend._run_indexer(
        layer,
        ctx,
        None,
        q_lens,
        ctx_lens,
        CSA2SharedRuntime(index_cache=k_int8, index_scale=k_scale, index_block_table=block_table, compress_ratio=1),
    )
    assert out is not None and ref is not None
    assert out.shape == ref.shape == (2, 32, topk)
    for seq, ql in enumerate(q_lens):
        r_set = set(ref[seq, ql - 1].cpu().tolist()) - {-1}
        o_set = set(out[seq, ql - 1].cpu().tolist()) - {-1}
        assert len(r_set & o_set) / len(r_set) >= 0.98
        # Padded tail queries beyond q_len remain -1
        if ql < 32:
            assert (out[seq, ql:] == -1).all()


@pytest.mark.skipif(not _is_ascend_a3(), reason="requires Ascend 910 A3")
def test_csa2_ascendc_v3_indexer_works_with_acl_graph_capture_and_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    batch, ctx_len, topk, page_size = 4, 2048, 512, 128
    pages_per_seq = ctx_len // page_size
    total_pages = batch * pages_per_seq

    backend = _make_backend(
        device,
        ratios=[1, 1],
        kv_sources=[0],
        idx_sources=[0, 1],
        cand_source=0,
        topk=topk,
    )
    gen = torch.Generator(device="cpu").manual_seed(7)
    k_bf16 = torch.randn((total_pages, page_size, 1, 128), generator=gen, dtype=torch.bfloat16).to(device)
    k_int8, k_scale = _quantize_indexer_rows_int8(k_bf16)
    q_idx = torch.randn((batch, 32, 128), generator=gen, dtype=torch.bfloat16).to(device)
    weights = torch.rand((batch, 32), generator=gen, dtype=torch.bfloat16).to(device)
    block_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(batch, pages_per_seq)
    ctx_lens = torch.full((batch,), ctx_len, dtype=torch.int32, device=device)
    positions = ctx_lens - 1
    ctx = Csa2LayerContext(
        x=torch.empty((batch, 16), dtype=torch.bfloat16, device=device),
        qr=torch.empty((batch, 16), dtype=torch.bfloat16, device=device),
        positions=positions,
        cos_sin_cache=_identity_cos_sin(ctx_len + 16, device),
    )
    layer0 = _FakeIndexerLayer(0, q_idx, weights)
    layer1 = _FakeIndexerLayer(1, q_idx, weights)
    monkeypatch.setenv("XLLM_V41_ASCENDC_INDEXER", "1")

    def run_pair() -> tuple[torch.Tensor, torch.Tensor]:
        shared = CSA2SharedRuntime(
            index_cache=k_int8,
            index_scale=k_scale,
            index_block_table=block_table,
            compress_ratio=1,
        )
        o0 = backend._run_indexer(layer0, ctx, None, [1] * batch, ctx_lens, shared)
        o1 = backend._run_indexer(layer1, ctx, None, [1] * batch, ctx_lens, shared)
        assert o0 is not None and o1 is not None
        return o0, o1

    # Eager reference (same INT8 V3 path)
    eager0, eager1 = run_pair()
    torch.npu.synchronize()

    # Verify repeated replay produces identical outputs
    # (Capture uses pre-allocated fixed inputs on stream)
    shared_static = CSA2SharedRuntime(
        index_cache=k_int8,
        index_scale=k_scale,
        index_block_table=block_table,
        compress_ratio=1,
    )
    dsa_graph = SimpleNamespace(is_acl_graph=True, graph_token_capacity=ctx_len)
    # Warmup metadata cache
    backend._run_indexer(layer0, ctx, dsa_graph, [1] * batch, ctx_lens, shared_static)
    backend._run_indexer(layer1, ctx, dsa_graph, [1] * batch, ctx_lens, shared_static)
    torch.npu.synchronize()

    stream = torch.npu.Stream()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g, stream=stream):
        cap0 = backend._run_indexer(layer0, ctx, dsa_graph, [1] * batch, ctx_lens, shared_static)
        cap1 = backend._run_indexer(layer1, ctx, dsa_graph, [1] * batch, ctx_lens, shared_static)
    torch.npu.synchronize()
    g.replay()
    torch.npu.synchronize()
    assert cap0 is not None and cap1 is not None
    torch.testing.assert_close(cap0.cpu(), eager0.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(cap1.cpu(), eager1.cpu(), atol=0, rtol=0)
