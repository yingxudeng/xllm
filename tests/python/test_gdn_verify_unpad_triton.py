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
"""Unit tests for fused Ascend Triton Qwen3.5 GDN verify unpad-gather."""

from __future__ import annotations

import pytest
import torch

from xllm.python.model_executor.forward_context import ForwardContext, forward_context


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return bool(torch.npu.is_available())


def _reference_unpad(output: torch.Tensor, packed_to_dense: torch.Tensor) -> torch.Tensor:
    padded = torch.cat((output, torch.zeros_like(output[:1])), dim=0)
    return padded.index_select(0, packed_to_dense)


def test_triton_gdn_verify_unpad_cpu_and_eager_gates() -> None:
    from xllm.python.kernels_npu.triton.gdn_verify_unpad import triton_gdn_verify_unpad

    src = torch.randn((8, 512), dtype=torch.bfloat16)
    idx = torch.tensor([0, 3, 8, 2], dtype=torch.int64)
    assert triton_gdn_verify_unpad(src, idx, force=True) is None
    assert triton_gdn_verify_unpad(src, idx) is None


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize(
    ("batch_size", "width", "value_dim", "dtype"),
    [
        (1, 4, 2048, torch.bfloat16),
        (4, 4, 2048, torch.bfloat16),
        (16, 4, 2048, torch.bfloat16),
        (32, 4, 4096, torch.bfloat16),
        (64, 4, 1024, torch.bfloat16),
        (64, 6, 3072, torch.bfloat16),
        (16, 4, 1536, torch.float16),
        (8, 4, 512, torch.float32),
    ],
)
def test_triton_gdn_verify_unpad_matches_reference(
    batch_size: int,
    width: int,
    value_dim: int,
    dtype: torch.dtype,
) -> None:
    from xllm.python.kernels_npu.triton.gdn_verify_unpad import triton_gdn_verify_unpad

    device = torch.device("npu:0")
    torch.manual_seed(batch_size + value_dim)
    num_src = batch_size * width
    num_out = max(1, (num_src * 3) // 4)
    src = torch.randn((num_src, value_dim), dtype=dtype, device=device)
    # Include in-range rows and sentinel (== num_src) rows that must zero-fill.
    idx = torch.randint(0, num_src + 1, (num_out,), dtype=torch.int64, device=device)
    idx[-1] = num_src

    assert triton_gdn_verify_unpad(src, idx) is None

    with forward_context(
        ForwardContext(attention_backend=None, metadata=None, device=device, layer_caches=[], acl_graph=object())
    ):
        got = triton_gdn_verify_unpad(src, idx)
    assert got is not None
    ref = _reference_unpad(src, idx)
    assert torch.equal(got, ref)


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
def test_triton_gdn_verify_unpad_int32_empty_and_npu_graph() -> None:
    from xllm.python.kernels_npu.triton.gdn_verify_unpad import triton_gdn_verify_unpad

    device = torch.device("npu:0")
    torch.manual_seed(9)
    src = torch.randn((128, 2048), dtype=torch.bfloat16, device=device)
    idx = torch.randint(0, 129, (96,), dtype=torch.int32, device=device)
    ref = _reference_unpad(src, idx.to(torch.int64))

    with forward_context(
        ForwardContext(attention_backend=None, metadata=None, device=device, layer_caches=[], acl_graph=object())
    ):
        empty = triton_gdn_verify_unpad(src, torch.empty((0,), dtype=torch.int64, device=device))
        assert empty is not None and empty.shape == (0, 2048)

        _ = triton_gdn_verify_unpad(src, idx)
        torch.npu.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            out = triton_gdn_verify_unpad(src, idx)
        torch.npu.synchronize()
        g.replay()
        torch.npu.synchronize()
    assert out is not None
    assert torch.equal(out, ref)
    del g, out
    torch.npu.empty_cache()
