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
"""Unit tests for fused Ascend Triton visual-embedding scatter."""

from __future__ import annotations

import pytest
import torch


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return bool(torch.npu.is_available())


def test_triton_scatter_visual_embeds_cpu_fallback() -> None:
    from xllm.python.kernels_npu.triton.scatter_visual_embeds import triton_scatter_visual_embeds

    inputs = torch.randn((16, 128), dtype=torch.bfloat16)
    ids = torch.zeros((16,), dtype=torch.int64)
    embeds = torch.randn((4, 128), dtype=torch.bfloat16)
    assert triton_scatter_visual_embeds(inputs, ids, 99, embeds, validate_count=True, force=True) is False


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize(
    ("num_tokens", "num_visual", "hidden_size", "embed_dtype", "out_dtype"),
    [
        (512, 256, 3584, torch.bfloat16, torch.bfloat16),
        (2048, 1024, 3584, torch.bfloat16, torch.bfloat16),
        (4096, 2048, 4096, torch.bfloat16, torch.bfloat16),
        (1024, 512, 5120, torch.float32, torch.bfloat16),
        (4096, 1024, 1280, torch.float16, torch.bfloat16),
        (512, 0, 1280, torch.bfloat16, torch.bfloat16),
        (0, 0, 1280, torch.bfloat16, torch.bfloat16),
    ],
)
def test_triton_scatter_visual_embeds_matches_reference(
    num_tokens: int,
    num_visual: int,
    hidden_size: int,
    embed_dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> None:
    from xllm.python.kernels_npu.triton.scatter_visual_embeds import triton_scatter_visual_embeds

    device = torch.device("npu:0")
    torch.manual_seed(num_tokens + num_visual + hidden_size)
    token_id = 248056
    ids = torch.arange(num_tokens, dtype=torch.int64, device=device) % 100
    if num_visual > 0:
        positions = torch.randperm(num_tokens, device=device)[:num_visual]
        ids[positions] = token_id
    base = torch.randn((num_tokens, hidden_size), dtype=out_dtype, device=device)
    embeds = torch.randn((num_visual, hidden_size), dtype=embed_dtype, device=device)

    ref = base.clone()
    mask = ids == token_id
    if mask.any():
        ref[mask] = embeds.to(ref.dtype)

    got_validated = base.clone()
    assert triton_scatter_visual_embeds(got_validated, ids, token_id, embeds, validate_count=True, force=True) is True
    assert torch.equal(got_validated, ref)

    got_unvalidated = base.clone()
    assert triton_scatter_visual_embeds(got_unvalidated, ids, token_id, embeds, validate_count=False) is True
    assert torch.equal(got_unvalidated, ref)


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
def test_triton_scatter_visual_embeds_validation_and_multi_modality() -> None:
    from xllm.python.kernels_npu.triton.scatter_visual_embeds import triton_scatter_visual_embeds

    device = torch.device("npu:0")
    torch.manual_seed(11)
    ids = torch.zeros((64,), dtype=torch.int64, device=device)
    ids[4:12] = 248056
    ids[20:30] = 248057
    base = torch.randn((64, 1536), dtype=torch.bfloat16, device=device)
    img_emb = torch.randn((8, 1536), dtype=torch.bfloat16, device=device)
    vid_emb = torch.randn((10, 1536), dtype=torch.float32, device=device)

    # Shape mismatch must raise ValueError when validate_count=True.
    bad_emb = torch.randn((7, 1536), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="visual embedding shape"):
        triton_scatter_visual_embeds(base.clone(), ids, 248056, bad_emb, validate_count=True, force=True)

    # Sequential image + video modality scatters match reference exactly.
    ref = base.clone()
    ref[ids == 248056] = img_emb.to(ref.dtype)
    ref[ids == 248057] = vid_emb.to(ref.dtype)

    got = base.clone()
    assert triton_scatter_visual_embeds(got, ids, 248056, img_emb, validate_count=True, force=True) is True
    assert triton_scatter_visual_embeds(got, ids, 248057, vid_emb, validate_count=True, force=True) is True
    assert torch.equal(got, ref)


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
def test_triton_scatter_visual_embeds_small_validated_gate() -> None:
    from xllm.python.kernels_npu.triton.scatter_visual_embeds import triton_scatter_visual_embeds

    device = torch.device("npu:0")
    ids = torch.zeros((64,), dtype=torch.int64, device=device)
    ids[:4] = 248056
    base = torch.randn((64, 1024), dtype=torch.bfloat16, device=device)
    emb = torch.randn((4, 1024), dtype=torch.bfloat16, device=device)
    # Small validated payload falls back to PyTorch for zero regression.
    assert triton_scatter_visual_embeds(base, ids, 248056, emb, validate_count=True) is False
