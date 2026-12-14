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

"""Unit tests for Ascend Triton CP row-sharding and zero-fill kernels."""

from __future__ import annotations

import pytest
import torch

from xllm.python.kernels_npu.triton.cp_shard import (
    triton_cp_shard_rows,
    triton_cp_zero_fill_local_rows,
)


def test_triton_cp_shard_cpu_returns_none() -> None:
    x = torch.randn(2048, 6144, dtype=torch.bfloat16)
    idx = torch.arange(1024, dtype=torch.int64)
    valid = torch.ones(1024, dtype=torch.bool)
    assert triton_cp_shard_rows(x, idx, valid) is None
    assert triton_cp_zero_fill_local_rows(x[:1024], valid, leading_seq_dim=False) is None


def test_triton_cp_shard_and_zero_fill_npu_bit_exact() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU not available")

    device = torch.device("npu:0")

    # Small tensors below byte thresholds return None cleanly (zero Eager regression).
    x_small = torch.randn(512, 6144, dtype=torch.bfloat16, device=device)
    idx_small = torch.arange(256, dtype=torch.int64, device=device)
    valid_small = torch.ones(256, dtype=torch.bool, device=device)
    assert triton_cp_shard_rows(x_small, idx_small, valid_small) is None
    assert triton_cp_zero_fill_local_rows(x_small[:256], valid_small, leading_seq_dim=False) is None

    # Non-4-byte-aligned row width returns None cleanly.
    x_odd = torch.randn(4096, 3073, dtype=torch.bfloat16, device=device)
    idx_odd = torch.arange(2048, dtype=torch.int64, device=device)
    valid_odd = torch.ones(2048, dtype=torch.bool, device=device)
    assert triton_cp_shard_rows(x_odd, idx_odd, valid_odd) is None

    # Large BF16/FP32/INT32 tensors with NaN/Inf on row 0 (gathered by padded rows).
    for shape, dtype in (
        ((4096, 6144), torch.bfloat16),
        ((4096, 2048), torch.int32),
        ((4096, 16, 128), torch.float32),
    ):
        t_local = shape[0]
        if dtype.is_floating_point:
            x = torch.randn(t_local * 2, *shape[1:], dtype=dtype, device=device)
            x[0] = float("nan")
            local_in = torch.randn(*shape, dtype=dtype, device=device)
            local_in[-1] = float("inf")
        else:
            x = torch.randint(0, 10000, (t_local * 2, *shape[1:]), dtype=dtype, device=device)
            local_in = torch.randint(0, 10000, shape, dtype=dtype, device=device)

        valid = torch.ones(t_local, dtype=torch.bool, device=device)
        valid[-17:] = False
        idx = torch.where(
            valid,
            torch.arange(1, t_local + 1, dtype=torch.int64, device=device),
            torch.zeros(t_local, dtype=torch.int64, device=device),
        )

        got_shard = triton_cp_shard_rows(x, idx, valid)
        assert got_shard is not None
        mask_view = valid.view(t_local, *([1] * (x.ndim - 1)))
        ref_shard = x.index_select(0, idx).masked_fill(~mask_view, 0)
        assert torch.equal(got_shard.view(torch.int32), ref_shard.view(torch.int32))
        assert not got_shard.isnan().any() if dtype.is_floating_point else True

        got_zf = triton_cp_zero_fill_local_rows(local_in, valid, leading_seq_dim=False)
        assert got_zf is not None
        ref_zf = local_in.masked_fill(~mask_view, 0)
        assert torch.equal(got_zf.view(torch.int32), ref_zf.view(torch.int32))
        assert not got_zf.isinf().any() if dtype.is_floating_point else True

        # Also test leading_seq_dim=True ([1, T_local, ...]) as used by GLM-5.3-Flash KDA.
        local_3d = local_in.unsqueeze(0)
        got_zf3 = triton_cp_zero_fill_local_rows(local_3d, valid, leading_seq_dim=True)
        assert got_zf3 is not None
        assert torch.equal(got_zf3.view(torch.int32), ref_zf.unsqueeze(0).view(torch.int32))
