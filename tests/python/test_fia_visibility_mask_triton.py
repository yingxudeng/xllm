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


def _load_kernel_module():
    spec = importlib.util.spec_from_file_location(
        "fia_visibility_mask_test",
        ROOT / "xllm/python/kernels_npu/triton/fia_visibility_mask.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fia_visibility_mask_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def _ref_visibility_mask(
    kv_lengths: torch.Tensor,
    query_width: int,
    kv_capacity: int,
    *,
    causal: bool,
    sliding_window: int,
) -> torch.Tensor:
    lengths = kv_lengths.view(-1, 1, 1, 1)
    key_positions = torch.arange(kv_capacity, dtype=torch.int64, device=lengths.device).view(1, 1, 1, -1)
    if sliding_window > 0 or (causal and query_width > 1):
        rows = torch.arange(query_width, dtype=torch.int64, device=lengths.device).view(1, 1, -1, 1)
        query_positions = lengths.to(torch.int64) - query_width + rows
        mask = key_positions > query_positions if causal else key_positions >= lengths
        if sliding_window > 0:
            mask = mask | (key_positions <= query_positions - sliding_window)
    else:
        mask = key_positions >= lengths
    return mask.expand(-1, 1, query_width, -1).contiguous()


def test_fia_visibility_mask_cpu_returns_none() -> None:
    mod = _load_kernel_module()
    lens = torch.tensor([16, 32], dtype=torch.int32)
    assert mod.triton_fia_visibility_mask(lens, 4, 64, causal=True) is None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_fia_visibility_mask_npu_exact_and_graph() -> None:
    mod = _load_kernel_module()
    device = torch.device("npu:0")

    # Eager non-causal Q=1 without sliding window stays on fallback (returns None)
    lens_q1 = torch.tensor([16, 64], dtype=torch.int32, device=device)
    assert mod.triton_fia_visibility_mask(lens_q1, 1, 128, causal=False, sliding_window=0) is None

    cases = [
        (4, 4, 256, True, 0, torch.int32, False),
        (16, 4, 2048, True, 0, torch.int32, True),
        (8, 8, 3000, True, 512, torch.int64, False),  # non-pow2 K > 2048 (multi-chunk)
        (6, 1, 1024, False, 128, torch.int32, False),
        (12, 4, 1024, False, 256, torch.int32, True),
    ]
    for b, q, k, causal, sw, dtype, use_out in cases:
        lens = torch.randint(0, k + 1, (b,), dtype=dtype, device=device)
        out = torch.empty((b, 1, q, k), dtype=torch.bool, device=device) if use_out else None
        got = mod.triton_fia_visibility_mask(lens, q, k, causal=causal, sliding_window=sw, out=out)
        assert got is not None
        if use_out:
            assert got is out
        ref = _ref_visibility_mask(lens, q, k, causal=causal, sliding_window=sw)
        assert torch.equal(got, ref)

    # Verify NPUGraph capture enables even Q=1 non-causal sw=0 and replays bit-exact
    lens_g = torch.randint(1, 2048, (16,), dtype=torch.int32, device=device)
    out_g = torch.empty((16, 1, 1, 2048), dtype=torch.bool, device=device)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        got_g = mod.triton_fia_visibility_mask(lens_g, 1, 2048, causal=False, sliding_window=0, out=out_g)
    assert got_g is out_g
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(out_g, _ref_visibility_mask(lens_g, 1, 2048, causal=False, sliding_window=0))
    del g
    torch.npu.empty_cache()
