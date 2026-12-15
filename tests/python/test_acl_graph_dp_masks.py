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


def _load_triton_masks_module():
    spec = importlib.util.spec_from_file_location(
        "acl_graph_dp_masks_test",
        ROOT / "xllm/python/kernels_npu/triton/acl_graph_dp_masks.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["acl_graph_dp_masks_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_acl_graph_module():
    for pkg in (
        "scripts",
        "xllm",
        "xllm.python",
        "xllm.python.attention",
        "xllm.python.model_executor",
        "xllm.python.model_executor.runners",
        "xllm.python.kernels_npu",
        "xllm.python.kernels_npu.triton",
    ):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = []
            sys.modules[pkg] = m
    logger_mod = types.ModuleType("scripts.logger")
    logger_mod.logger = types.SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    sys.modules["scripts.logger"] = logger_mod
    att_mod = types.ModuleType("xllm.python.attention.backend")
    for cls_name in ("AttentionBackend", "AttentionMetadata", "ExecutionMetadataSource"):
        setattr(att_mod, cls_name, type(cls_name, (), {}))
    sys.modules["xllm.python.attention.backend"] = att_mod
    fc_mod = types.ModuleType("xllm.python.model_executor.forward_context")

    class _EplbRuntimeState:
        def __init__(self, expert_load_data, decode_token_mask, is_graph_warmup=False):
            self.expert_load_data = expert_load_data
            self.decode_token_mask = decode_token_mask
            self.is_graph_warmup = is_graph_warmup

    fc_mod.EplbRuntimeState = _EplbRuntimeState
    for cls_name in ("AclGraphCaptureContext", "AclGraphExecutionState", "AclGraphTask", "ForwardContext"):
        setattr(fc_mod, cls_name, type(cls_name, (), {}))
    fc_mod.borrow_acl_graph_tensor = lambda t: t
    fc_mod.forward_context = lambda *a, **k: None
    sys.modules["xllm.python.model_executor.forward_context"] = fc_mod
    ib_mod = types.ModuleType("xllm.python.model_executor.input_batch")
    ib_mod.InputBatch = type("InputBatch", (), {})
    sys.modules["xllm.python.model_executor.input_batch"] = ib_mod
    base_mod = types.ModuleType("xllm.python.model_executor.runners.base")
    base_mod.BaseRunner = type("BaseRunner", (), {"__init__": lambda self, *a, **k: None})
    base_mod.ModelExecutionOutput = type("ModelExecutionOutput", (), {})
    sys.modules["xllm.python.model_executor.runners.base"] = base_mod
    dcg_mod = types.ModuleType("xllm.python.model_executor.runners.decode_cuda_graph")
    dcg_mod._CAPTURE_WARMUP_STEPS = 2
    sys.modules["xllm.python.model_executor.runners.decode_cuda_graph"] = dcg_mod
    sys.modules["xllm.python.kernels_npu.triton.acl_graph_dp_masks"] = _load_triton_masks_module()

    spec = importlib.util.spec_from_file_location(
        "acl_graph_runner_test",
        ROOT / "xllm/python/model_executor/runners/acl_graph.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["acl_graph_runner_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_acl_graph_is_padding_memoization_and_dp1_eplb_cpu() -> None:
    mod = _load_acl_graph_module()
    runner = mod.AclGraphRunner(None, None, torch.device("cpu"))
    runner.dp_size = 1

    class _DummyBuilder:
        metadata_type = object

        def allocate_persistent(self, batch, meta):
            return object()

        def update_persistent(self, ctx, batch, meta):
            pass

    runner.execution_metadata_builders = (_DummyBuilder(),)
    entry = mod.AclGraphEntry()
    entry.batch_size = 8
    entry.static_input_ids = torch.zeros(8, dtype=torch.int32)
    entry.static_positions = torch.zeros(8, dtype=torch.int32)
    entry.static_metadata = types.SimpleNamespace()

    def _make_batch(real_tokens: int):
        b = types.SimpleNamespace(
            num_reqs=1,
            query_start_loc=[0, real_tokens],
            input_ids=torch.zeros(real_tokens, dtype=torch.int32),
        )
        b.bind_graph_inputs = lambda ids, pos, pad: types.SimpleNamespace(is_padding=pad)
        return b

    for real_tokens in (3, 3, 8, 0, 5):
        runner._bind_graph_input_batch(entry, _make_batch(real_tokens))
        expected = torch.tensor([i >= real_tokens for i in range(8)], dtype=torch.bool)
        assert entry.is_padding is not None and torch.equal(entry.is_padding, expected)
        assert entry.is_padding_real_tokens == real_tokens

    # DP=1 EPLB full-bucket (skip zero) and partial-bucket via _prepare_graph_eplb_state
    load_tensor = torch.zeros(4, dtype=torch.int32)
    entry.graph = object()
    entry.eplb = types.SimpleNamespace(
        expert_load_data=load_tensor,
        decode_token_mask=torch.full((8,), 99, dtype=torch.int32),
        is_graph_warmup=False,
    )
    full_src = torch.arange(1, 9, dtype=torch.int32)
    eplb_full = types.SimpleNamespace(expert_load_data=load_tensor, decode_token_mask=full_src, is_graph_warmup=False)
    runner._prepare_graph_eplb_state(entry, eplb_full, types.SimpleNamespace())
    assert torch.equal(entry.eplb.decode_token_mask, full_src)

    part_src = torch.arange(10, 14, dtype=torch.int32)
    eplb_part = types.SimpleNamespace(expert_load_data=load_tensor, decode_token_mask=part_src, is_graph_warmup=False)
    runner._prepare_graph_eplb_state(entry, eplb_part, types.SimpleNamespace())
    assert torch.equal(entry.eplb.decode_token_mask, torch.tensor([10, 11, 12, 13, 0, 0, 0, 0], dtype=torch.int32))


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_acl_graph_dp_masks_npu_exact() -> None:
    masks_mod = _load_triton_masks_module()
    device = torch.device("npu:0")

    for dp, bucket in ((2, 64), (4, 64), (16, 128), (32, 256)):
        mask_opt = torch.full((dp * bucket,), 7, dtype=torch.int8, device=device)
        mask_ref = torch.empty_like(mask_opt)
        for step in range(4):
            counts = tuple((r * 7 + step * 5) % (bucket + 1) for r in range(dp))
            mask_ref.zero_()
            for r, c in enumerate(counts):
                if c:
                    mask_ref[r * bucket : r * bucket + c].fill_(1)
            assert masks_mod.fill_mega_moe_token_mask_npu(mask_opt, counts, bucket)
            torch.npu.synchronize()
            assert torch.equal(mask_opt, mask_ref)

    for dp, bucket in ((4, 64), (8, 256), (16, 1536), (32, 128)):
        counts = tuple(0 if r % 5 == 0 else ((r * 13 + 3) % bucket) + 1 for r in range(dp))
        src = torch.randint(1, 100, (sum(counts),), dtype=torch.int32, device=device)
        dst_opt = torch.full((dp * bucket,), -7, dtype=torch.int32, device=device)
        dst_ref = torch.zeros_like(dst_opt)
        off = 0
        for r, c in enumerate(counts):
            if c:
                dst_ref[r * bucket : r * bucket + c].copy_(src[off : off + c])
            off += c
        assert masks_mod.scatter_eplb_decode_mask_npu(dst_opt, src, counts, bucket)
        torch.npu.synchronize()
        assert torch.equal(dst_opt, dst_ref)
