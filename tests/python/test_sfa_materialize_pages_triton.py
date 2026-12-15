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
from pathlib import Path

import pytest
import torch


def _load_triton_module():
    path = Path(__file__).resolve().parents[2] / "xllm/python/kernels_npu/triton/sfa_materialize_pages.py"
    spec = importlib.util.spec_from_file_location("sfa_materialize_pages_standalone", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def test_triton_materialize_sfa_pages_cpu_fallback() -> None:
    mod = _load_triton_module()
    nope = torch.randn((8, 128, 1, 512), dtype=torch.bfloat16)
    rope = torch.randn((8, 128, 1, 64), dtype=torch.bfloat16)
    ids = torch.arange(4, dtype=torch.int64)
    assert mod.triton_materialize_sfa_pages(nope, rope, ids, ids, 5) is None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_triton_materialize_sfa_pages_npu_bit_exact() -> None:
    mod = _load_triton_module()
    device = torch.device("npu")

    # Small page copy (<4 MiB) must cleanly return None.
    nope_s = torch.randn((32, 128, 1, 512), dtype=torch.bfloat16, device=device)
    rope_s = torch.randn((32, 128, 1, 64), dtype=torch.bfloat16, device=device)
    ids_s = torch.arange(16, dtype=torch.int64, device=device)
    assert mod.triton_materialize_sfa_pages(nope_s, rope_s, ids_s, ids_s, 17) is None

    # Bit-exact verification across BF16/FP16/INT8, int32/int64 IDs, and reserved zero pages.
    torch.manual_seed(31)
    for num_pairs, page_count, dtype, idx_dtype in (
        (64, 65, torch.bfloat16, torch.int64),
        (128, 130, torch.bfloat16, torch.int32),
        (64, 64, torch.float16, torch.int64),
        (96, 100, torch.int8, torch.int64),
    ):
        pool_pages = 256
        if dtype == torch.int8:
            nope = torch.randint(-128, 127, (pool_pages, 128, 1, 512), dtype=dtype, device=device)
            rope = torch.randint(-128, 127, (pool_pages, 128, 1, 64), dtype=dtype, device=device)
        else:
            nope = torch.randn((pool_pages, 128, 1, 512), dtype=dtype, device=device)
            rope = torch.randn((pool_pages, 128, 1, 64), dtype=dtype, device=device)
        src_ids = torch.randperm(pool_pages, device=device)[:num_pairs].to(idx_dtype).contiguous()
        dst_ids = torch.randperm(page_count, device=device)[:num_pairs].to(idx_dtype).contiguous()

        ref_n = nope.new_zeros((page_count, *nope.shape[1:]))
        ref_r = rope.new_zeros((page_count, *rope.shape[1:]))
        ref_n.index_copy_(0, dst_ids.to(torch.int64), nope.index_select(0, src_ids.to(torch.int64)))
        ref_r.index_copy_(0, dst_ids.to(torch.int64), rope.index_select(0, src_ids.to(torch.int64)))

        out = mod.triton_materialize_sfa_pages(nope, rope, src_ids, dst_ids, page_count)
        assert out is not None
        tri_n, tri_r = out
        assert torch.equal(tri_n, ref_n)
        assert torch.equal(tri_r, ref_r)
