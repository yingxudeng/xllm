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

"""Contiguous per-sequence CP queries with replicated global KV writes for DeepSeek-V4."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

from xllm.python import distributed


@dataclass
class DeepseekV4CpContext:
    """Contiguous query segments retaining global position IDs."""

    cp_rank: int
    local_row_indices: torch.Tensor
    restore_indices: torch.Tensor
    tokens_per_rank: list[int]
    local_q_seq_lens: list[int]
    local_kv_seq_lens: list[int]
    local_kv_cu_seq_lens: torch.Tensor
    global_q_cu_seq_lens: torch.Tensor
    global_rope_by_ratio: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    _local_contiguous_slice: tuple[int, int] | None = None
    _restore_is_identity: bool = False

    def shard_rows(self, global_tensor: torch.Tensor) -> torch.Tensor:
        if self._local_contiguous_slice is not None:
            start, length = self._local_contiguous_slice
            return global_tensor.narrow(0, start, length)
        indices = (
            self.local_row_indices
            if self.local_row_indices.device == global_tensor.device
            else self.local_row_indices.to(global_tensor.device)
        )
        return global_tensor.index_select(0, indices)

    def gather_restore(self, local_tensor: torch.Tensor) -> torch.Tensor:
        # Uneven gathers concatenate valid rank-local rows in the order used by restore_indices.
        gathered = distributed.all_gather_variable(
            local_tensor.contiguous(),
            self.tokens_per_rank,
            self.cp_rank,
            "cp",
        )
        if self._restore_is_identity:
            return gathered
        restore = (
            self.restore_indices
            if self.restore_indices.device == gathered.device
            else self.restore_indices.to(gathered.device)
        )
        return gathered.index_select(0, restore)


def build_deepseek_v4_cp_context(
    cp_size: int,
    cp_rank: int,
    global_q_seq_lens: Sequence[int],
    global_kv_seq_lens: Sequence[int],
    device: torch.device | None = None,
) -> DeepseekV4CpContext | None:
    """Build a contiguous DeepSeek-V4 CP plan for one prefill forward."""
    if cp_size <= 1:
        return None
    if len(global_q_seq_lens) != len(global_kv_seq_lens):
        raise ValueError(
            "DeepSeek-V4 CP expects one kv length per q length: "
            f"{len(global_q_seq_lens)} q vs {len(global_kv_seq_lens)} kv"
        )

    if len(global_q_seq_lens) == 1:
        q_len = int(global_q_seq_lens[0])
        kv_len = int(global_kv_seq_lens[0])
        if not 0 <= q_len <= kv_len:
            message = f"DeepSeek-V4 CP expects 0 <= query length <= KV length, got {q_len} and {kv_len}"
            raise ValueError(message)
        segment = (q_len + cp_size - 1) // cp_size
        tokens_per_rank = [
            min(min(rank * segment, q_len) + segment, q_len) - min(rank * segment, q_len) for rank in range(cp_size)
        ]
        if min(tokens_per_rank) == 0:
            return None
        local_start = min(cp_rank * segment, q_len)
        local_len = tokens_per_rank[cp_rank]
        local_end = local_start + local_len
        local_q = [local_len]
        local_kv = [kv_len - q_len + local_end]
        local_rows = torch.arange(local_start, local_end, dtype=torch.int64, device=device)
        restore = torch.arange(q_len, dtype=torch.int64, device=device)
        return DeepseekV4CpContext(
            cp_rank=cp_rank,
            local_row_indices=local_rows,
            restore_indices=restore,
            tokens_per_rank=tokens_per_rank,
            local_q_seq_lens=local_q,
            local_kv_seq_lens=local_kv,
            local_kv_cu_seq_lens=torch.tensor([0, local_kv[0]], dtype=torch.int32, device=device),
            global_q_cu_seq_lens=torch.tensor([0, q_len], dtype=torch.int32, device=device),
            _local_contiguous_slice=(local_start, local_len),
            _restore_is_identity=True,
        )

    rows_by_rank: list[list[int]] = [[] for _ in range(cp_size)]
    local_q: list[int] = []
    local_kv: list[int] = []
    offset = 0
    for q_len, kv_len in zip(global_q_seq_lens, global_kv_seq_lens, strict=False):
        if not 0 <= q_len <= kv_len:
            message = f"DeepSeek-V4 CP expects 0 <= query length <= KV length, got {q_len} and {kv_len}"
            raise ValueError(message)
        segment = (q_len + cp_size - 1) // cp_size
        for rank, rows in enumerate(rows_by_rank):
            start = min(rank * segment, q_len)
            end = min(start + segment, q_len)
            rows.extend(range(offset + start, offset + end))
            if rank == cp_rank:
                local_q.append(end - start)
                local_kv.append(kv_len - q_len + end)
        offset += q_len
    tokens_per_rank = [len(rows) for rows in rows_by_rank]
    if min(tokens_per_rank) == 0:
        return None

    global_rows = torch.tensor([row for rows in rows_by_rank for row in rows], dtype=torch.int64)
    restore = torch.empty_like(global_rows)
    restore[global_rows] = torch.arange(global_rows.numel(), dtype=torch.int64)

    q_lens = torch.tensor(global_q_seq_lens, dtype=torch.int32)
    kv_lens = torch.tensor(local_kv, dtype=torch.int32)
    zero = torch.zeros(1, dtype=torch.int32)
    return DeepseekV4CpContext(
        cp_rank=cp_rank,
        local_row_indices=torch.tensor(rows_by_rank[cp_rank], dtype=torch.int64).to(device),
        restore_indices=restore.to(device),
        tokens_per_rank=tokens_per_rank,
        local_q_seq_lens=local_q,
        local_kv_seq_lens=local_kv,
        local_kv_cu_seq_lens=torch.cat((zero, torch.cumsum(kv_lens, dim=0, dtype=torch.int32))).to(device),
        global_q_cu_seq_lens=torch.cat((zero, torch.cumsum(q_lens, dim=0, dtype=torch.int32))).to(device),
    )
