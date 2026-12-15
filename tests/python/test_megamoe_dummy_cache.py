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


def _load_builder_module():
    root = Path(__file__).resolve().parents[2]
    meta_path = root / "xllm/python/layers/npu/mega_moe_metadata.py"
    bldr_path = root / "xllm/python/layers/npu/mega_moe_metadata_builder.py"
    saved = {}
    try:
        for name in (
            "xllm",
            "xllm.python",
            "xllm.python.layers",
            "xllm.python.layers.npu",
            "xllm.python.layers.npu.mega_moe_metadata",
        ):
            saved[name] = sys.modules.get(name)
        for name in ("xllm", "xllm.python", "xllm.python.layers", "xllm.python.layers.npu"):
            sys.modules[name] = types.ModuleType(name)
        mspec = importlib.util.spec_from_file_location("xllm.python.layers.npu.mega_moe_metadata", meta_path)
        assert mspec is not None and mspec.loader is not None
        mmod = importlib.util.module_from_spec(mspec)
        sys.modules["xllm.python.layers.npu.mega_moe_metadata"] = mmod
        mspec.loader.exec_module(mmod)

        bspec = importlib.util.spec_from_file_location("mega_moe_builder_standalone", bldr_path)
        assert bspec is not None and bspec.loader is not None
        bmod = importlib.util.module_from_spec(bspec)
        sys.modules["mega_moe_builder_standalone"] = bmod
        bspec.loader.exec_module(bmod)
        return bmod
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def test_non_owner_megamoe_dummy_metadata_cached_per_capacity() -> None:
    bmod = _load_builder_module()
    cfg = types.SimpleNamespace(
        tp_rank=1,
        dp_size=1,
        dp_rank=0,
        hidden_size=4096,
        num_experts_per_tok=10,
        mega_moe_num_max_tokens_per_rank=512,
    )
    builder = bmod.TokenOwnerMegaMoeMetadataBuilder(cfg)
    meta = types.SimpleNamespace(
        dp_execution_token_counts=(32,), mega_moe_token_mask=None, slot_mapping=torch.empty(0, dtype=torch.int32)
    )
    batch32 = types.SimpleNamespace(
        num_tokens_after_padding=32,
        input_ids=torch.zeros(32, dtype=torch.int32),
        query_start_loc=[0, 32],
    )
    m1 = builder.build(batch32, meta)
    m2 = builder.build(batch32, meta)
    assert m1 is m2
    assert m1.active_token_mask is not None and int(m1.active_token_mask[0]) == 1
    assert int(m1.active_token_mask[1:].sum()) == 0
    assert m1.dummy_input is not None and m1.dummy_input.shape == (32, 4096)
    assert m1.dummy_topk_weights is not None and m1.dummy_topk_weights.shape == (32, 10)
    assert m1.dummy_topk_ids is not None and m1.dummy_topk_ids.shape == (32, 10)

    # Different token_capacity gets its own cached entry.
    meta64 = types.SimpleNamespace(
        dp_execution_token_counts=(64,), mega_moe_token_mask=None, slot_mapping=torch.empty(0, dtype=torch.int32)
    )
    batch64 = types.SimpleNamespace(
        num_tokens_after_padding=64,
        input_ids=torch.zeros(64, dtype=torch.int32),
        query_start_loc=[0, 64],
    )
    m3 = builder.build(batch64, meta64)
    assert m3 is not m1 and m3.dummy_input is not None and m3.dummy_input.shape == (64, 4096)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_non_owner_megamoe_dummy_metadata_cached_on_npu() -> None:
    bmod = _load_builder_module()
    device = torch.device("npu:0")
    cfg = types.SimpleNamespace(
        tp_rank=1,
        dp_size=1,
        dp_rank=0,
        hidden_size=4096,
        num_experts_per_tok=10,
        mega_moe_num_max_tokens_per_rank=512,
    )
    builder = bmod.TokenOwnerMegaMoeMetadataBuilder(cfg)
    meta = types.SimpleNamespace(
        dp_execution_token_counts=(64,),
        mega_moe_token_mask=None,
        slot_mapping=torch.empty(0, dtype=torch.int32, device=device),
    )
    batch = types.SimpleNamespace(
        num_tokens_after_padding=64,
        input_ids=torch.zeros(64, dtype=torch.int32, device=device),
        query_start_loc=[0, 64],
    )
    m1 = builder.build(batch, meta)
    m2 = builder.build(batch, meta)
    assert m1 is m2
    assert m1.dummy_input is not None and m1.dummy_input.device == device
    assert m1.active_token_mask is not None and int(m1.active_token_mask[0].item()) == 1
