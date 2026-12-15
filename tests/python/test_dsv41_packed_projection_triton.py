# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Regression tests for DeepSeek-V4.1 persistent Triton packed projection split."""

import pytest
import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None

from xllm_kernel.ops.attention.dsv41._triton.packed_projection import split_packed_projection

pytestmark = pytest.mark.skipif(
    torch_npu is None or not torch.npu.is_available(),
    reason="Ascend NPU required",
)


@pytest.mark.parametrize("num_rows", [1, 16, 63, 64, 129, 256, 513, 1024])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_split_packed_projection_bit_exact(num_rows: int, dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    query_width = 1536
    kv_width = 576
    packed = torch.randn((num_rows, query_width + kv_width), device="npu", dtype=dtype)
    q, kv = split_packed_projection(packed, query_width)
    assert q.is_contiguous()
    assert kv.is_contiguous()
    assert torch.equal(q, packed[:, :query_width].contiguous())
    assert torch.equal(kv, packed[:, query_width:].contiguous())


def test_split_packed_projection_fallback_wide_and_npu_graph() -> None:
    torch.manual_seed(7)
    # Wide projection (>2048) exercises the fallback kernel path.
    wide = torch.randn((128, 3072), device="npu", dtype=torch.bfloat16)
    wq, wkv = split_packed_projection(wide, 2560)
    assert torch.equal(wq, wide[:, :2560].contiguous())
    assert torch.equal(wkv, wide[:, 2560:].contiguous())

    # NPUGraph capture/replay on persistent path (num_rows >= 64).
    packed = torch.randn((256, 1536 + 576), device="npu", dtype=torch.bfloat16)
    _ = split_packed_projection(packed, 1536)
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        gq, gkv = split_packed_projection(packed, 1536)
    packed.copy_(torch.randn_like(packed))
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(gq, packed[:, :1536].contiguous())
    assert torch.equal(gkv, packed[:, 1536:].contiguous())
    del g
    torch.npu.empty_cache()
