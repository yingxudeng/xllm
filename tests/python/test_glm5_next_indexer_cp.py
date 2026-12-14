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

"""Unit tests for GLM-5.3-Flash CP DSA/indexer partitioning and padded kPool."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from xllm.python.attention import npu_paged_attention
from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend
from xllm.python.model_executor.cp_utils import build_cp_context, cp_real_query_rows
from xllm.python.models import glm5_next


def _make_indexer(
    *,
    hidden_size: int = 8,
    q_lora_rank: int = 4,
    n_heads: int = 2,
    head_dim: int = 4,
    topk: int = 4,
    index_kpool: int = 2,
    always_select_tail: bool = True,
) -> glm5_next.Glm5NextIndexer:
    idx = glm5_next.Glm5NextIndexer.__new__(glm5_next.Glm5NextIndexer)
    nn.Module.__init__(idx)
    idx.n_heads = n_heads
    idx.head_dim = head_dim
    idx.topk = topk
    idx.index_kpool = index_kpool
    idx.index_kpool_compress = True
    idx.index_kpool_always_select_tail = always_select_tail
    idx.wq_b = nn.Linear(q_lora_rank, n_heads * head_dim, bias=False)
    idx.wk = nn.Linear(hidden_size, head_dim, bias=False)
    idx.weights_proj = nn.Linear(hidden_size, n_heads, bias=False)
    idx._wk_weights_weight = None
    return idx


def test_cp_real_query_rows_covers_every_global_row_disjointly() -> None:
    for q_lens, cp_size in (([8], 2), ([13], 4), ([6, 5], 2)):
        seen: list[int] = []
        for rank in range(cp_size):
            ctx = build_cp_context(q_lens, q_lens, cp_size, rank, torch.device("cpu"))
            rows = cp_real_query_rows(ctx)
            assert rows.numel() == ctx.query_index.numel()
            seen.extend(rows.tolist())
        assert sorted(seen) == list(range(sum(q_lens)))


def test_project_key_weights_slices_head_weights_to_cp_query_rows() -> None:
    idx = _make_indexer()
    hidden = torch.randn(1, 6, 8)
    full_k, full_w = idx._project_key_weights(hidden)
    query_rows = torch.tensor([0, 4, 5], dtype=torch.long)
    cp_k, cp_w = idx._project_key_weights(hidden, query_rows=query_rows)
    torch.testing.assert_close(cp_k, full_k)
    torch.testing.assert_close(cp_w[0, query_rows], full_w[0, query_rows])
    untouched = torch.tensor([1, 2, 3], dtype=torch.long)
    assert torch.equal(cp_w[0, untouched], torch.zeros_like(cp_w[0, untouched]))


def test_select_topk_fused_cp_paged_tnd_and_causal_tail() -> None:
    idx = _make_indexer(topk=4, index_kpool=4, always_select_tail=True)
    ctx = build_cp_context([10], [10], cp_size=2, cp_rank=0, device=torch.device("cpu"))
    query_rows = cp_real_query_rows(ctx)
    qr = torch.randn(1, 10, 4)
    weights = torch.randn(1, 10, 2)
    positions = torch.arange(10, dtype=torch.int64).unsqueeze(0)
    pool_cache = torch.zeros(2, 4, 1, 4)
    pool_block_table = torch.tensor([[0, 1]], dtype=torch.int32)
    captured: dict[str, object] = {}

    def fake_pki(query, pk, w, tails, topk, pool_size, **kw):
        captured["query_shape"] = tuple(query.shape)
        captured["layout_q"] = kw["layout_q"]
        captured["layout_k"] = kw["layout_k"]
        captured["mask_mode"] = kw["mask_mode"]
        captured["actual_seq_q"] = kw["actual_seq_q"].tolist()
        captured["actual_seq_k"] = kw["actual_seq_k"].tolist()
        # Return pool-expanded indices [0, 1, 2, 3] plus tail slots.
        n = query.shape[0]
        base = torch.tensor([0, 1, 2, 3, -1, -1, -1], dtype=torch.int32)
        return base.unsqueeze(0).expand(n, -1).clone(), torch.empty(0)

    fwd_ctx = SimpleNamespace(layer_shared_cache={})
    with (
        patch.object(glm5_next, "get_forward_context", return_value=fwd_ctx),
        patch.object(glm5_next.kernels, "pool_key_indexer", side_effect=fake_pki),
    ):
        local_out = idx._select_topk_fused_cp_paged(
            qr, weights, positions, query_rows, pool_cache, pool_block_table, ctx, 10, local_output=True
        )
        global_out = idx._select_topk_fused_cp_paged(
            qr, weights, positions, query_rows, pool_cache, pool_block_table, ctx, 10, local_output=False
        )

    assert captured["layout_q"] == "TND"
    assert captured["layout_k"] == "PA_BBND"
    assert captured["mask_mode"] == 3
    # Rank 0 owns real rows + 1 dummy guard row.
    assert captured["query_shape"][0] == query_rows.numel() + 1
    assert local_out.shape == (ctx.total_local, 1, idx.topk_output_width)
    assert global_out.shape == (10, 1, idx.topk_output_width)
    # Local real rows match global scattered rows exactly.
    torch.testing.assert_close(local_out[ctx.query_index], global_out[query_rows])
    # Position 9 (row 9 -> local index 4 if owned by rank 0) has tail_start=8 -> tail [8, 9, -1] at slots [4..6].
    pos9_mask = query_rows == 9
    if pos9_mask.any():
        row9 = global_out[9, 0].tolist()
        assert row9[4:7] == [8, 9, -1]


def test_select_topk_fused_pa_compacts_padded_eager_rows() -> None:
    idx = _make_indexer(topk=4, index_kpool=2, always_select_tail=True)
    q = torch.randn(2, 2, 2, 4)
    w = torch.randn(2, 2, 2)
    mask = torch.tensor([[True, False], [True, True]])
    positions = torch.tensor([[2, 0], [4, 5]], dtype=torch.int64)
    pool_cache = torch.zeros(2, 4, 1, 4)
    block_table = torch.tensor([[0], [1]], dtype=torch.int32)
    seen_rows: list[int] = []

    def fake_pki(query, pk, weights, tail_k, topk, rate, **kw):
        seen_rows.append(query.shape[0])
        assert kw["sparse_indices_mode"] == 1
        out = torch.arange(topk + rate - 1, dtype=torch.int32).unsqueeze(0).expand(query.shape[0], -1).clone()
        return out, torch.empty(0)

    with (
        patch.object(glm5_next, "in_acl_graph", return_value=False),
        patch.object(glm5_next.kernels, "pool_key_indexer", side_effect=fake_pki),
    ):
        result = idx._select_topk_fused_pa(
            q, w, torch.tensor([3, 6], dtype=torch.int32), mask, pool_cache, block_table, query_positions=positions
        )

    assert result is not None
    # Only the 3 valid rows ran through pool_key_indexer; the masked row is restored to -1.
    assert seen_rows == [3]
    assert result.shape == (2, 2, idx.topk_output_width)
    assert torch.equal(result[0, 1], torch.full((idx.topk_output_width,), -1, dtype=torch.long))
    assert (result[0, 0] >= 0).all()
    assert (result[1, 1] >= 0).all()


def test_execute_mla_cp_local_query_topk_output_and_guards() -> None:
    backend = object.__new__(NpuPagedAttentionBackend)
    backend.scale = 1.0
    backend._metadata = SimpleNamespace(
        has_kv_shard=False,
        kv_split_size=1,
        slot_mapping=torch.arange(4, dtype=torch.int64),
    )
    backend._block_table_i32 = torch.tensor([[0]], dtype=torch.int32)
    nope_cache = torch.zeros(1, 8, 2)
    backend._kv_caches = [SimpleNamespace(key=nope_cache, value=None)]
    backend._mla_actual_seq_q = torch.tensor([4], dtype=torch.int32)
    backend._mla_actual_seq_kv = torch.tensor([4], dtype=torch.int32)
    cp_context = build_cp_context([4], [4], cp_size=2, cp_rank=0, device=torch.device("cpu"))
    layer = SimpleNamespace(layer_id=0, supports_cp_nope_prefill=True)

    q_local = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
    k_global = torch.ones(4, 1, 2)
    topk_local = torch.tensor([[[0]], [[3]]], dtype=torch.int32)

    with (
        patch.object(
            npu_paged_attention,
            "get_forward_context",
            return_value=SimpleNamespace(cp_context=cp_context),
        ),
        patch.object(npu_paged_attention, "reshape_paged_cache"),
        patch.object(npu_paged_attention.kernels, "sparse_flash_attention_out", side_effect=lambda q, *a, **kw: q * 2),
    ):
        out = backend.execute_mla(
            q_local,
            None,
            k_global,
            None,
            layer,
            topk=topk_local,
            cp_local_output=True,
            cp_local_query=True,
            cp_local_topk=True,
        )
        assert out.shape == (cp_context.total_local, 1, 2)
        torch.testing.assert_close(out, q_local * 2)

        with pytest.raises(ValueError, match="CP-local MLA queries require CP-local output"):
            backend.execute_mla(q_local, None, k_global, None, layer, topk=topk_local, cp_local_query=True)
        with pytest.raises(ValueError, match="CP-local MLA indices require CP-local output"):
            backend.execute_mla(q_local, None, k_global, None, layer, topk=topk_local, cp_local_topk=True)
