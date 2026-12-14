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

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from xllm.python.layers.linear import ColumnParallelLinear, maybe_pack_lm_head_nz
from xllm.python.models.base import PyModelBase


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


class _DummyCausalLM(PyModelBase):
    def __init__(self, vocab: int, hidden: int, device: torch.device, *, tie: bool = False) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden, dtype=torch.bfloat16, device=device)
        self.lm_head = ColumnParallelLinear(hidden, vocab, tp_size=1, dtype=torch.bfloat16, device=device)
        if tie:
            self.lm_head.weight = self.model.embed_tokens.weight


def test_cpu_is_noop() -> None:
    model = _DummyCausalLM(16384, 64, torch.device("cpu"))
    assert model.prepare_lm_head_nz() is False
    assert maybe_pack_lm_head_nz(model.lm_head.weight) is False


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_npu_lm_head_nz_packing_guards_and_parity() -> None:
    import torch_npu

    torch_npu.npu.config.allow_internal_format = True
    device = torch.device("npu:0")
    torch.manual_seed(0)

    # Small vocab (< 16000) stays ND.
    small = _DummyCausalLM(8192, 256, device)
    assert small.prepare_lm_head_nz() is False
    assert torch_npu.get_npu_format(small.lm_head.weight.data) != 29

    # Tied parameter sharing embed_tokens storage stays ND.
    tied = _DummyCausalLM(16384, 256, device, tie=True)
    assert tied.prepare_lm_head_nz() is False
    assert torch_npu.get_npu_format(tied.lm_head.weight.data) != 29

    # Untied large lm_head packs to Fractal-NZ (format 29), is idempotent, and matches ND bit-for-bit.
    large = _DummyCausalLM(32320, 4096, device)
    with torch.no_grad():
        large.lm_head.weight.normal_(std=0.02)
    x = torch.randn(16, 4096, dtype=torch.bfloat16, device=device)
    ref_logits = large.compute_logits(x, None)

    assert large.prepare_lm_head_nz() is True
    assert torch_npu.get_npu_format(large.lm_head.weight.data) == 29
    assert large.prepare_lm_head_nz() is True

    nz_logits = large.compute_logits(x, None)
    assert torch.equal(ref_logits, nz_logits)
