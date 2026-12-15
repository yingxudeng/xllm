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
"""Unit tests for fused Ascend Triton SFA-DCP LSE packing and KV+RoPE gather."""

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


def test_sfa_dcp_triton_ops_cpu_fallback() -> None:
    from xllm.python.kernels_npu.triton.sfa_dcp_ops import (
        triton_dcp_gather_pack_kv_rope,
        triton_pack_dcp_output_max_sum,
    )

    out = torch.randn((4, 8, 64), dtype=torch.bfloat16)
    smax = torch.randn((4, 8, 1), dtype=torch.float32)
    ssum = torch.rand((4, 8, 1), dtype=torch.float32) + 0.1
    send = torch.empty((2, 4, 4, 68), dtype=torch.bfloat16)
    assert triton_pack_dcp_output_max_sum(out, smax, ssum, 2, send, force=True) is False

    kv_nope = torch.randn((8, 16, 1, 64), dtype=torch.bfloat16)
    key_rope = torch.randn((8, 16, 1, 16), dtype=torch.bfloat16)
    ids = torch.tensor([0, 3, 5], dtype=torch.int64)
    assert triton_dcp_gather_pack_kv_rope(kv_nope, key_rope, ids, force=True) is None


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize(
    ("num_tokens", "num_heads", "head_dim", "dcp_size", "dtype"),
    [
        (1, 128, 512, 4, torch.bfloat16),
        (4, 128, 512, 4, torch.bfloat16),
        (32, 128, 512, 4, torch.bfloat16),
        (64, 128, 512, 8, torch.bfloat16),
        (32, 64, 512, 4, torch.bfloat16),
        (16, 128, 512, 4, torch.float16),
        (8, 32, 128, 4, torch.float32),
    ],
)
def test_triton_pack_dcp_output_max_sum_matches_reference(
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    dcp_size: int,
    dtype: torch.dtype,
) -> None:
    from xllm.python.kernels_npu.triton.dcp_packed_a2a import (
        fused_dcp_lse_combine,
        pack_dcp_output_lse,
        packed_send_shape,
    )
    from xllm.python.kernels_npu.triton.sfa_dcp_ops import triton_pack_dcp_output_max_sum

    device = torch.device("npu:0")
    torch.manual_seed(num_tokens + num_heads)
    out = torch.randn((num_tokens, num_heads, head_dim), dtype=dtype, device=device)
    smax = torch.randn((num_tokens, num_heads, 1), dtype=torch.float32, device=device) * 3.0
    ssum = torch.rand((num_tokens, num_heads, 1), dtype=torch.float32, device=device) * 10.0 + 0.1
    send_shape = packed_send_shape(num_tokens, num_heads, head_dim, dcp_size, scatter_dim=1, dtype=dtype)
    send_ref = torch.empty(send_shape, dtype=dtype, device=device)
    send_got = torch.empty(send_shape, dtype=dtype, device=device)

    lse_ref = (smax + torch.log(ssum)).reshape(num_tokens, num_heads)
    pack_dcp_output_lse(out, lse_ref, dcp_size, scatter_dim=1, send=send_ref)
    assert triton_pack_dcp_output_max_sum(out, smax, ssum, dcp_size, send_got) is True

    assert torch.equal(send_got[..., :head_dim], send_ref[..., :head_dim])
    comb_ref = fused_dcp_lse_combine(send_ref, head_dim, scatter_dim=1)
    comb_got = fused_dcp_lse_combine(send_got, head_dim, scatter_dim=1)
    tol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
    assert (comb_got.float() - comb_ref.float()).abs().max().item() <= tol


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
def test_triton_pack_dcp_output_max_sum_graph_gate_and_capture() -> None:
    from xllm.python.kernels_npu.triton.dcp_packed_a2a import packed_send_shape
    from xllm.python.kernels_npu.triton.sfa_dcp_ops import triton_pack_dcp_output_max_sum

    device = torch.device("npu:0")
    # Small graph batch (T=1, H=128 -> 128 rows < 256) returns False to avoid regression.
    out_small = torch.randn((1, 128, 512), dtype=torch.bfloat16, device=device)
    smax_small = torch.randn((1, 128, 1), dtype=torch.float32, device=device)
    ssum_small = torch.rand((1, 128, 1), dtype=torch.float32, device=device) + 0.1
    send_small = torch.empty(
        packed_send_shape(1, 128, 512, 4, scatter_dim=1, dtype=torch.bfloat16), dtype=torch.bfloat16, device=device
    )
    with forward_context(
        ForwardContext(attention_backend=None, metadata=None, device=device, layer_caches=[], acl_graph=object())
    ):
        assert triton_pack_dcp_output_max_sum(out_small, smax_small, ssum_small, 4, send_small) is False

    # Larger graph batch (T=16, H=128 -> 2048 rows) captures and replays cleanly.
    out = torch.randn((16, 128, 512), dtype=torch.bfloat16, device=device)
    smax = torch.randn((16, 128, 1), dtype=torch.float32, device=device)
    ssum = torch.rand((16, 128, 1), dtype=torch.float32, device=device) + 0.1
    send = torch.empty(
        packed_send_shape(16, 128, 512, 4, scatter_dim=1, dtype=torch.bfloat16), dtype=torch.bfloat16, device=device
    )
    ref = torch.empty_like(send)
    with forward_context(
        ForwardContext(attention_backend=None, metadata=None, device=device, layer_caches=[], acl_graph=object())
    ):
        assert triton_pack_dcp_output_max_sum(out, smax, ssum, 4, ref) is True
        torch.npu.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            ok = triton_pack_dcp_output_max_sum(out, smax, ssum, 4, send)
        assert ok is True
        torch.npu.synchronize()
        g.replay()
        torch.npu.synchronize()
    assert torch.equal(send, ref)
    del g, send
    torch.npu.empty_cache()


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize(
    ("num_valid", "block_size", "dtype", "force"),
    [
        (16, 64, torch.bfloat16, True),
        (64, 128, torch.float16, True),
        (512, 128, torch.bfloat16, False),
    ],
)
def test_triton_dcp_gather_pack_kv_rope_matches_reference(
    num_valid: int,
    block_size: int,
    dtype: torch.dtype,
    force: bool,
) -> None:
    from xllm.python.kernels_npu.triton.sfa_dcp_ops import triton_dcp_gather_pack_kv_rope

    device = torch.device("npu:0")
    torch.manual_seed(num_valid + block_size)
    num_pool = num_valid + 32
    kv_nope = torch.randn((num_pool, block_size, 1, 512), dtype=dtype, device=device)
    key_rope = torch.randn((num_pool, block_size, 1, 64), dtype=dtype, device=device)
    ids = torch.randperm(num_pool, device=device)[:num_valid].to(torch.int64)

    if force:
        # Small payload returns None without force to avoid dispatch regression.
        assert triton_dcp_gather_pack_kv_rope(kv_nope, key_rope, ids) is None

    got = triton_dcp_gather_pack_kv_rope(kv_nope, key_rope, ids, force=force)
    assert got is not None
    ref = torch.cat([torch.index_select(kv_nope, 0, ids), torch.index_select(key_rope, 0, ids)], dim=-1)
    assert torch.equal(got, ref)
