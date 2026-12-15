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

"""Unit tests for Glm5NextIndexer cached varlen scatter/gather index plan."""

from __future__ import annotations

import sys
import types
from itertools import accumulate

import pytest
import torch

import xllm.python as xllm_python

if not getattr(xllm_python, "_RUNTIME_INITIALIZED", False):
    sys.modules.setdefault("xllm.python.kernels", types.ModuleType("xllm.python.kernels"))
    sys.modules.setdefault("xllm.python.distributed", types.ModuleType("xllm.python.distributed"))
    xllm_python.kernels = sys.modules["xllm.python.kernels"]
    xllm_python.distributed = sys.modules["xllm.python.distributed"]

from xllm.python.model_executor.forward_context import ForwardContext, forward_context  # noqa: E402
from xllm.python.models.glm5_next import Glm5NextIndexer  # noqa: E402


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401

        return torch.npu.is_available()
    except Exception:
        return False


def _devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if _has_npu():
        devs.append(torch.device("npu"))
    return devs


@pytest.mark.parametrize("q_lens", [[1, 3], [16, 48, 32, 64], [1, 128, 7, 33, 64]])
@pytest.mark.parametrize("device", _devices())
def test_varlen_index_plan_matches_reference(q_lens: list[int], device: torch.device) -> None:
    num_tokens = sum(q_lens)
    num_seqs = len(q_lens)
    max_q = max(q_lens)

    starts_t = torch.tensor(list(accumulate(q_lens, initial=0))[:-1], device=device, dtype=torch.int64)
    lens_t = torch.tensor(q_lens, device=device, dtype=torch.int64)
    q_offsets = torch.arange(max_q, device=device, dtype=torch.int64)
    ref_valid = q_offsets[None, :] < lens_t[:, None]
    ref_src = (starts_t[:, None] + q_offsets[None, :]).clamp(max=num_tokens - 1).reshape(-1)

    src_flat, valid, back_flat = Glm5NextIndexer._varlen_index_plan(q_lens, num_tokens, max_q, device)
    assert torch.equal(src_flat, ref_src)
    assert torch.equal(valid, ref_valid)

    topk = torch.arange(num_seqs * max_q * 17, device=device, dtype=torch.int64).view(num_seqs, max_q, 17)
    ref_unpad = topk[ref_valid].reshape(num_tokens, 1, -1).to(torch.int32)
    opt_unpad = topk.reshape(num_seqs * max_q, -1).index_select(0, back_flat).reshape(num_tokens, 1, -1).to(torch.int32)
    assert torch.equal(opt_unpad, ref_unpad)


@pytest.mark.parametrize("device", _devices())
def test_varlen_index_plan_reuses_buffers_within_forward_context(device: torch.device) -> None:
    q_lens = [5, 19, 8]
    num_tokens = sum(q_lens)
    max_q = max(q_lens)

    ctx = ForwardContext(None, device, None, [])
    with forward_context(ctx):
        plan1 = Glm5NextIndexer._varlen_index_plan(q_lens, num_tokens, max_q, device)
        plan2 = Glm5NextIndexer._varlen_index_plan(q_lens, num_tokens, max_q, device)
        assert plan1[0] is plan2[0]
        assert plan1[1] is plan2[1]
        assert plan1[2] is plan2[2]

    ctx2 = ForwardContext(None, device, None, [])
    with forward_context(ctx2):
        plan3 = Glm5NextIndexer._varlen_index_plan(q_lens, num_tokens, max_q, device)
        assert plan3[0] is not plan1[0]
        assert torch.equal(plan3[0], plan1[0])
