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

"""Unit tests for the DeepSeek-V4 prefill CP context plan.

These tests pin the pure arithmetic of the Python port to the C++ reference so
CP sharding bugs cannot hide behind device collectives. They run on CPU.
"""

from __future__ import annotations

import torch

from xllm.python.model_executor.v4_cp_context import build_deepseek_v4_cp_context


def test_multi_sequence_cp_context_builds_rank_major_plan() -> None:
    ctx = build_deepseek_v4_cp_context(
        3,
        1,
        [5, 2, 6],
        [8, 4, 9],
    )
    assert ctx is not None
    assert ctx.global_q_cu_seq_lens.dtype == torch.int32
    assert ctx.local_kv_cu_seq_lens.dtype == torch.int32
    assert ctx.local_q_seq_lens == [2, 1, 2]
    assert ctx.local_kv_seq_lens == [7, 4, 7]
    assert ctx.tokens_per_rank == [5, 5, 3]
    assert ctx.local_row_indices.tolist() == [2, 3, 6, 9, 10]
    # After rank-major gather: [0,1,5,7,8, 2,3,6,9,10, 4,11,12].
    assert ctx.restore_indices[2] == 5
    assert ctx.restore_indices[3] == 6
    assert ctx.restore_indices[6] == 7


def test_gather_restore_uses_uneven_cp_ranks(monkeypatch) -> None:
    """Pin CP restore to the uneven ``tokens_per_rank`` collective path."""
    ctx = build_deepseek_v4_cp_context(2, 1, [5], [5])
    assert ctx is not None
    assert ctx.tokens_per_rank == [3, 2]

    captured: dict[str, object] = {}

    class _FakeXllmDistributed:
        @staticmethod
        def all_gather_variable(
            tensor: torch.Tensor,
            token_counts: list[int],
            rank: int,
            group_name: str,
        ) -> torch.Tensor:
            captured["tensor"] = tensor
            captured["token_counts"] = list(token_counts)
            captured["rank"] = rank
            captured["group_name"] = group_name
            # Simulate rank-major all_gather for [3, 2].
            return torch.arange(5, dtype=torch.int64).reshape(5, 1)

    import xllm.python.model_executor.v4_cp_context as cp_module

    fake = _FakeXllmDistributed()
    monkeypatch.setattr(cp_module, "distributed", fake)
    result = ctx.gather_restore(torch.arange(2, dtype=torch.int64).reshape(2, 1))
    assert captured["token_counts"] == [3, 2]
    assert captured["rank"] == 1
    assert captured["group_name"] == "cp"
    assert result.tolist() == [[0], [1], [2], [3], [4]]


def test_single_seq_cp_uses_zero_copy_narrow_and_identity_restore(monkeypatch) -> None:
    ctx = build_deepseek_v4_cp_context(2, 1, [5], [8])
    assert ctx is not None
    assert ctx._local_contiguous_slice == (3, 2)
    assert ctx._restore_is_identity is True
    assert ctx.local_row_indices.tolist() == [3, 4]
    assert ctx.restore_indices.tolist() == [0, 1, 2, 3, 4]

    global_tensor = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    sharded = ctx.shard_rows(global_tensor)
    assert torch.equal(sharded, global_tensor.index_select(0, ctx.local_row_indices))
    # Zero-copy view shares underlying storage with global_tensor.
    assert sharded.untyped_storage().data_ptr() == global_tensor.untyped_storage().data_ptr()

    gathered_buf = global_tensor.clone()
    monkeypatch.setattr(
        "xllm.python.model_executor.v4_cp_context.distributed.all_gather_variable",
        lambda local, tokens_per_rank, cp_rank, group_name: gathered_buf,
    )
    restored = ctx.gather_restore(sharded)
    assert restored is gathered_buf

    # Multi-sequence batches retain non-identity restore and non-contiguous shard behavior.
    multi = build_deepseek_v4_cp_context(2, 1, [3, 4], [3, 4])
    assert multi is not None
    assert multi._local_contiguous_slice is None
    assert multi._restore_is_identity is False
    multi_tensor = torch.arange(28, dtype=torch.float32).reshape(7, 4)
    assert torch.equal(multi.shard_rows(multi_tensor), multi_tensor.index_select(0, multi.local_row_indices))
