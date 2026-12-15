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


def _load_builder_module():
    for pkg in ("xllm", "xllm.python", "xllm.python.attention", "xllm.python.model_executor"):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = []
            sys.modules[pkg] = m

    for mod_name, rel in (
        ("xllm.python.attention.dense_dcp_metadata", "xllm/python/attention/dense_dcp_metadata.py"),
        ("xllm.python.attention.kv_shard_layout", "xllm/python/attention/kv_shard_layout.py"),
    ):
        spec = importlib.util.spec_from_file_location(mod_name, ROOT / rel)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)

    spec = importlib.util.spec_from_file_location(
        "dense_dcp_metadata_builder_test",
        ROOT / "xllm/python/attention/dense_dcp_metadata_builder.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dense_dcp_metadata_builder_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_step(device: torch.device, capacity: int, kv_lens: list[int], slots: list[int], dcp_size: int, dcp_rank: int):
    num_tokens = len(kv_lens)
    batch = types.SimpleNamespace(
        num_tokens=num_tokens,
        num_tokens_after_padding=capacity,
        num_reqs=num_tokens,
        is_dummy=False,
        num_scheduled_tokens=[1] * num_tokens,
        num_computed_tokens=[0] * num_tokens,
        input_ids=torch.zeros(num_tokens, dtype=torch.int32, device=device),
    )
    meta = types.SimpleNamespace(
        is_prefill=False,
        is_chunked_prefill=False,
        max_query_len=1,
        has_kv_shard=True,
        kv_split_size=dcp_size,
        kv_split_rank=dcp_rank,
        local_slot_mapping=torch.tensor(slots, dtype=torch.int32, device=device),
        kv_seq_lens_host_values=kv_lens,
        block_table=torch.zeros((max(capacity, num_tokens), 4), dtype=torch.int32, device=device),
    )
    return batch, meta


def _run_sequence_test(device: torch.device) -> None:
    mod = _load_builder_module()
    builder = mod.DenseDcpMetadataBuilder(dcp_size=2, dcp_rank=1)
    builder.bind_layer_caches([types.SimpleNamespace(key=torch.empty(2, 16, 1, 8, device=device))])

    b0, m0 = _make_step(device, capacity=8, kv_lens=[32, 32, 32, 32], slots=[10, 11, 12, 13], dcp_size=2, dcp_rank=1)
    persistent = builder.allocate_persistent(b0, m0)

    # Sequence of transitions: full -> partial (shrinks tail!) -> same (memo hit!) -> empty shard mix -> grow back
    steps = [
        ([32] * 8, list(range(100, 108))),
        ([32, 4, 32, 0], [20, 21, 22, 23]),
        ([32, 4, 32, 0], [30, 31, 32, 33]),
        ([32, 32, 32, 32, 32, 32], [40, 41, 42, 43, 44, 45]),
        ([0, 32], [50, 51]),
    ]
    for kv_lens, slots in steps:
        batch, meta = _make_step(device, capacity=8, kv_lens=kv_lens, slots=slots, dcp_size=2, dcp_rank=1)
        builder.update_persistent(persistent, batch, meta)
        if device.type == "npu":
            torch.npu.synchronize()
        expected_slots = torch.tensor(slots + [-1] * (8 - len(slots)), dtype=torch.int32, device=device)
        assert torch.equal(persistent.local_slot_mapping, expected_slots)
        # Rank 1 with physical_block_size=16 owns tokens [16..31], so kv_len <= 16 -> empty on rank 1
        expected_empty = torch.tensor(
            [[v <= 16] for v in kv_lens] + [[True]] * (8 - len(kv_lens)),
            dtype=torch.bool,
            device=device,
        )
        assert torch.equal(persistent.empty_kv_shards, expected_empty)


def test_dense_dcp_update_persistent_cpu() -> None:
    _run_sequence_test(torch.device("cpu"))


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_dense_dcp_update_persistent_npu() -> None:
    _run_sequence_test(torch.device("npu:0"))
