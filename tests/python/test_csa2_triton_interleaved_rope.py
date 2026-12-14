"""Tests for DeepSeek-V4.1 CSA2 fused tiled Triton interleaved RoPE kernel."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

from xllm.python.attention import csa2_attention as csa2


def _ref_interleaved_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    half = cos_sin_cache.size(-1) // 2
    rows = cos_sin_cache.index_select(0, positions.reshape(-1).to(torch.int64))
    cos = rows[..., :half].to(torch.float32)
    sin = rows[..., half:].to(torch.float32)
    if inverse:
        sin = -sin
    for _ in range(x.dim() - 2):
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    dim = x.size(-1)
    tail = x[..., dim - 2 * half :].to(torch.float32)
    even = tail[..., 0::2]
    odd = tail[..., 1::2]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    rotated = rotated.flatten(-2).to(x.dtype)
    if 2 * half == dim:
        return rotated
    return torch.cat((x[..., : dim - 2 * half], rotated), dim=-1)


def test_interleaved_rope_cpu_fallback() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 8, 128, dtype=torch.bfloat16)
    pos = torch.tensor([0, 3, 7, 15], dtype=torch.int64)
    cache = torch.randn(32, 128, dtype=torch.float32)
    with mock.patch.object(csa2, "_get_csa2_triton_interleaved_rope") as spy:
        got = csa2.apply_interleaved_rope(x, pos, cache, inverse=True)
    spy.assert_not_called()
    assert torch.equal(got, _ref_interleaved_rope(x, pos, cache, inverse=True))


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_npu_triton_interleaved_rope_bit_exact() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(42)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for half, shapes in (
            (64, ((1, 128), (17, 32, 128), (64, 512))),
            (32, ((1, 512), (35, 512))),
        ):
            cache = torch.randn(256, 2 * half, device=device, dtype=torch.float32)
            for shape in shapes:
                x = torch.randn(shape, device=device, dtype=dtype)
                pos = torch.randint(0, 256, (shape[0],), device=device, dtype=torch.int64)
                for inv in (False, True):
                    got = csa2.apply_interleaved_rope(x, pos, cache, inverse=inv)
                    ref = _ref_interleaved_rope(x, pos, cache, inverse=inv)
                    assert torch.equal(got, ref), f"mismatch for {dtype} {shape} half={half} inv={inv}"

    empty = torch.empty(0, 32, 128, device=device, dtype=torch.bfloat16)
    pos0 = torch.empty(0, device=device, dtype=torch.int64)
    cache0 = torch.randn(16, 128, device=device, dtype=torch.float32)
    assert csa2.apply_interleaved_rope(empty, pos0, cache0).shape == (0, 32, 128)
