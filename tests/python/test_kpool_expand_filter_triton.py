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

"""Unit tests for fused NPU Triton KPool select_topk expand, filter, and tail compaction."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.kernels_npu.triton.kpool_expand_filter import triton_kpool_expand_filter
from xllm.python.models.glm5_next_kpool import append_causal_tail


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401

        return torch.npu.is_available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")


def _reference_expand_filter(
    selected: torch.Tensor,
    candidate_valid: torch.Tensor,
    pool_indices: torch.Tensor,
    key_valid: torch.Tensor,
    q_pos: torch.Tensor,
    attention_mask: torch.Tensor,
    kv_len: int,
    output_width: int,
    rate: int,
    append_unscored_tail: bool,
) -> torch.Tensor:
    batch_size, seq_len, select_k = selected.shape
    selected_valid = candidate_valid.gather(-1, selected)
    rate_off = torch.arange(rate, device=selected.device)
    sel_flat = (selected[..., None] * rate + rate_off).reshape(batch_size, -1)
    selected_indices = (
        pool_indices.reshape(batch_size, -1).gather(1, sel_flat).reshape(batch_size, seq_len, select_k, rate)
    )
    topk_indices = selected_indices.flatten(-2)
    topk_indices.masked_fill_(
        ~selected_valid[..., None].expand_as(selected_indices).flatten(-2),
        -1,
    )
    safe_pos = topk_indices.clamp(0, kv_len - 1)
    selected_key_valid = key_valid.gather(1, safe_pos.reshape(batch_size, -1)).reshape_as(safe_pos)
    pos_visible = (safe_pos <= q_pos[:, :, None]) & selected_key_valid & attention_mask[:, :, None]
    topk_indices.masked_fill_(~pos_visible, -1)
    if append_unscored_tail:
        topk_indices = append_causal_tail(topk_indices, q_pos, rate)
    if topk_indices.shape[-1] < output_width:
        topk_indices = F.pad(topk_indices, (0, output_width - topk_indices.shape[-1]), value=-1)
    topk_indices = topk_indices[..., :output_width]
    topk_indices.masked_fill_(~attention_mask[..., None], -1)
    return topk_indices.long()


@pytest.mark.parametrize(
    ("batch_size", "seq_len", "kv_len", "topk", "rate", "always_tail", "append_tail", "neg_qpos"),
    [
        (1, 1, 128, 64, 16, True, False, False),
        (2, 37, 256, 128, 16, True, False, False),
        (2, 65, 256, 512, 16, True, False, False),  # padding: select_k * rate < output_width
        (1, 33, 512, 128, 16, False, True, False),  # truncation: comb_w > output_width
        (3, 48, 512, 256, 16, True, True, True),  # includes q_pos < 0 & inactive rows
        (2, 29, 128, 64, 4, True, True, False),  # rate=4
        (2, 17, 64, 32, 1, False, False, False),  # rate=1
        (2, 17, 64, 32, 1, False, True, False),  # rate=1 with tail_len=0
    ],
)
def test_triton_kpool_expand_filter_matches_reference(
    batch_size: int,
    seq_len: int,
    kv_len: int,
    topk: int,
    rate: int,
    always_tail: bool,
    append_tail: bool,
    neg_qpos: bool,
) -> None:
    torch.manual_seed(batch_size * 100 + seq_len + rate + int(append_tail))
    n_pools = kv_len // rate
    select_k = min(topk // rate, n_pools)
    output_width = topk + (rate - 1 if always_tail else 0)

    selected = torch.randint(0, n_pools, (batch_size, seq_len, select_k), device="npu", dtype=torch.int64)
    cand_valid = torch.rand((batch_size, seq_len, n_pools), device="npu") > 0.25
    # Non-identity shuffled pool_indices (including some -1 invalid slots)
    perm = torch.randperm(n_pools * rate, device="npu", dtype=torch.int64)
    perm[::19] = -1
    pool_indices = perm.view(1, n_pools, rate).expand(batch_size, -1, -1).contiguous()
    key_valid = torch.rand((batch_size, kv_len), device="npu") > 0.15
    q_pos = torch.randint(0, kv_len, (batch_size, seq_len), device="npu", dtype=torch.int64)
    if neg_qpos:
        q_pos[:, 0] = -1
        q_pos[:, 1] = rate - 1  # complete pool boundary (tail empty)
        q_pos[:, 2] = rate  # 1-token tail
    attn_mask = torch.rand((batch_size, seq_len), device="npu") > 0.15
    attn_mask[0, -1] = False

    ref = _reference_expand_filter(
        selected,
        cand_valid,
        pool_indices,
        key_valid,
        q_pos,
        attn_mask,
        kv_len,
        output_width,
        rate,
        append_tail,
    )
    out = triton_kpool_expand_filter(
        selected,
        cand_valid,
        pool_indices,
        key_valid,
        q_pos,
        attn_mask,
        kv_len,
        output_width,
        rate,
        append_tail,
    )
    torch.npu.synchronize()
    assert out.dtype == torch.int64
    assert torch.equal(out, ref)
