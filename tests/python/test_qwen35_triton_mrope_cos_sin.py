"""Tests for Qwen3.5 / Qwen3.5-VL Ascend Triton mRoPE cos/sin gather."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from xllm.python.kernels_npu.triton.mrope_cos_sin import (
    supports_triton_build_mrope_cos_sin,
    triton_build_mrope_cos_sin,
)
from xllm.python.layers.qwen3_5.common import PartialRotaryEmbedding


def _ref_build_mrope_cos_sin(cache: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    rows = positions.shape[-1]
    rotary_dim = cache.shape[1]
    out = cache.new_empty((rows, 3 * rotary_dim))
    if positions.dim() == 1:
        gathered = cache.index_select(0, positions)
        out.view(rows, 3, rotary_dim).copy_(gathered.unsqueeze(1))
    else:
        indices = positions.transpose(0, 1).contiguous().view(-1)
        torch.index_select(cache, 0, indices, out=out.view(-1, rotary_dim))
    return out


def test_mrope_cos_sin_cpu_gate() -> None:
    rope = PartialRotaryEmbedding(256, 64, 1024, 1000000.0, torch.float32, torch.device("cpu"))
    pos_1d = torch.arange(8, dtype=torch.long)
    pos_2d = torch.stack((pos_1d, pos_1d + 1, pos_1d + 2), dim=0)
    assert not supports_triton_build_mrope_cos_sin(rope.cos_sin_cache, pos_1d, in_graph=True)
    assert torch.equal(rope.build_mrope_cos_sin(pos_1d), _ref_build_mrope_cos_sin(rope.cos_sin_cache, pos_1d))
    assert torch.equal(rope.build_mrope_cos_sin(pos_2d), _ref_build_mrope_cos_sin(rope.cos_sin_cache, pos_2d))


def test_mrope_cos_sin_npu_triton_parity_and_gating() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU not available")

    device = torch.device("npu:0")
    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        rope = PartialRotaryEmbedding(256, 64, 4096, 1000000.0, dtype, device)
        p1_small = torch.randint(0, 4096, (8,), dtype=torch.int64, device=device)
        p1 = torch.randint(0, 4096, (16,), dtype=torch.int64, device=device)
        p2_one = torch.randint(0, 4096, (3, 1), dtype=torch.int64, device=device)
        p2 = torch.randint(0, 4096, (3, 17), dtype=torch.int64, device=device)

        assert not supports_triton_build_mrope_cos_sin(rope.cos_sin_cache, p1, in_graph=False)
        assert not supports_triton_build_mrope_cos_sin(rope.cos_sin_cache, p1_small, in_graph=True)
        assert supports_triton_build_mrope_cos_sin(rope.cos_sin_cache, p1, in_graph=True)
        assert not supports_triton_build_mrope_cos_sin(rope.cos_sin_cache, p2_one, in_graph=True)
        assert supports_triton_build_mrope_cos_sin(rope.cos_sin_cache, p2, in_graph=True)

        for rows in (1, 8, 64, 1025):
            pos_1d = torch.randint(0, 4096, (rows,), dtype=torch.int32, device=device)
            assert torch.equal(
                triton_build_mrope_cos_sin(rope.cos_sin_cache, pos_1d),
                _ref_build_mrope_cos_sin(rope.cos_sin_cache, pos_1d.to(torch.long)),
            )
            if rows >= 2:
                pos_2d = torch.randint(0, 4096, (3, rows), dtype=torch.int64, device=device)
                assert torch.equal(
                    triton_build_mrope_cos_sin(rope.cos_sin_cache, pos_2d),
                    _ref_build_mrope_cos_sin(rope.cos_sin_cache, pos_2d),
                )

        # End-to-end call through PartialRotaryEmbedding.build_mrope_cos_sin under graph mode.
        with patch("xllm.python.model_executor.forward_context.in_acl_graph", return_value=True):
            assert torch.equal(rope.build_mrope_cos_sin(p2), _ref_build_mrope_cos_sin(rope.cos_sin_cache, p2))
