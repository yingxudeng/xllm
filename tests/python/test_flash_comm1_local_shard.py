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

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    return bool(hasattr(torch, "npu") and torch.npu.is_available())


def _load_flash_comm1_module():
    for pkg in (
        "xllm",
        "xllm.python",
        "xllm.python.layers",
        "xllm.python.model_executor",
        "xllm.python.attention",
    ):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = []
            sys.modules[pkg] = m
    dist_mod = types.ModuleType("xllm.python.distributed")
    sys.modules["xllm.python.distributed"] = dist_mod
    fc_mod = types.ModuleType("xllm.python.model_executor.forward_context")
    fc_mod.get_forward_context_or_none = lambda: None
    sys.modules["xllm.python.model_executor.forward_context"] = fc_mod
    spec = importlib.util.spec_from_file_location(
        "flash_comm1_local_shard_test",
        ROOT / "xllm/python/layers/flash_comm1.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["flash_comm1_local_shard_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def _reference_shard(hidden: torch.Tensor, local_num_tokens: int, tp_size: int, tp_rank: int) -> torch.Tensor:
    padding = local_num_tokens * tp_size - hidden.shape[0]
    padded = torch.nn.functional.pad(hidden, (0, 0, 0, padding)) if padding else hidden.contiguous()
    return padded.narrow(0, tp_rank * local_num_tokens, local_num_tokens).contiguous()


@pytest.mark.parametrize(
    ("num_tokens", "tp_size"),
    [
        (64, 4),  # exact multiple: zero padding
        (65, 4),  # partial last rank + full interior ranks
        (17, 4),  # last ranks entirely in padding region (start >= num_tokens)
        (129, 8),  # partial rank + empty tail ranks on TP8
    ],
)
def test_flash_comm1_shard_matches_full_pad_reference_cpu(num_tokens: int, tp_size: int) -> None:
    mod = _load_flash_comm1_module()
    alignment = 16 * tp_size
    padded_tokens = (num_tokens + alignment - 1) // alignment * alignment
    local_num_tokens = padded_tokens // tp_size
    hidden = torch.randn(num_tokens, 64, dtype=torch.bfloat16)

    for tp_rank in range(tp_size):
        ctx = mod.FlashComm1Context(num_tokens, local_num_tokens, tp_size, tp_rank)
        actual = ctx.shard(hidden)
        expected = _reference_shard(hidden, local_num_tokens, tp_size, tp_rank)
        assert actual.is_contiguous()
        assert torch.equal(actual, expected)
        # Interior ranks avoid full-batch padding allocation and return a zero-copy view.
        if (tp_rank + 1) * local_num_tokens <= num_tokens:
            assert actual.data_ptr() == hidden.narrow(0, tp_rank * local_num_tokens, local_num_tokens).data_ptr()


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_flash_comm1_shard_matches_reference_on_npu() -> None:
    mod = _load_flash_comm1_module()
    device = torch.device("npu:0")
    for num_tokens, tp_size in [(8195, 4), (16390, 8), (33, 8)]:
        alignment = 16 * tp_size
        padded_tokens = (num_tokens + alignment - 1) // alignment * alignment
        local_num_tokens = padded_tokens // tp_size
        hidden = torch.randn(num_tokens, 128, dtype=torch.bfloat16, device=device)
        for tp_rank in range(tp_size):
            ctx = mod.FlashComm1Context(num_tokens, local_num_tokens, tp_size, tp_rank)
            actual = ctx.shard(hidden)
            expected = _reference_shard(hidden, local_num_tokens, tp_size, tp_rank)
            assert actual.is_contiguous()
            assert torch.equal(actual, expected)
