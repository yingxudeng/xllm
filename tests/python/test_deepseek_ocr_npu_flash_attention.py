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
"""Unit tests for Ascend NPU FlashAttention in DeepSeek-OCR SAM & CLIP towers."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return bool(torch.npu.is_available())


def _load_ocr_classes():
    import types

    import xllm.python as xllm_py

    xllm_py._RUNTIME_INITIALIZED = True
    if "kernels" not in vars(xllm_py):
        xllm_py.kernels = types.SimpleNamespace()
    from xllm.python.models.deepseek_ocr import ClipAttention, SamAttention, _add_decomposed_rel_pos

    return SamAttention, ClipAttention, _add_decomposed_rel_pos


def _sam_reference(mod, x: torch.Tensor, add_rel_pos) -> torch.Tensor:
    b, h, w, _ = x.shape
    qkv = mod.qkv(x).reshape(b, h * w, 3, mod.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.reshape(3, b * mod.num_heads, h * w, -1).unbind(0)
    if mod.use_rel_pos:
        rel_h, rel_w = add_rel_pos(q, mod.rel_pos_h, mod.rel_pos_w, (h, w), (h, w))
        attn_bias = (rel_h + rel_w).view(b, mod.num_heads, h * w, h * w)
        out = F.scaled_dot_product_attention(
            q.view(b, mod.num_heads, h * w, -1),
            k.view(b, mod.num_heads, h * w, -1),
            v.view(b, mod.num_heads, h * w, -1),
            attn_mask=attn_bias,
        )
    else:
        out = F.scaled_dot_product_attention(
            q.view(b, mod.num_heads, h * w, -1),
            k.view(b, mod.num_heads, h * w, -1),
            v.view(b, mod.num_heads, h * w, -1),
        )
    out = out.view(b, mod.num_heads, h, w, -1).permute(0, 2, 3, 1, 4).reshape(b, h, w, -1)
    return mod.proj(out)


def _clip_reference(mod, x: torch.Tensor) -> torch.Tensor:
    bsz, seqlen, _ = x.shape
    qkv = mod.qkv_proj(x).view(bsz, seqlen, 3, mod.num_heads, mod.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    out = F.scaled_dot_product_attention(q, k, v)
    return mod.out_proj(out.permute(0, 2, 1, 3).reshape(bsz, seqlen, -1))


def test_deepseek_ocr_attention_cpu_fallback() -> None:
    SamAttention, ClipAttention, add_rel_pos = _load_ocr_classes()
    torch.manual_seed(0)
    sam = SamAttention(embedding_dim=192, num_heads=3, input_size=(4, 4))
    x_sam = torch.randn((2, 4, 4, 192), dtype=torch.float32)
    assert torch.allclose(sam(x_sam), _sam_reference(sam, x_sam, add_rel_pos), atol=1e-5, rtol=1e-5)

    clip = ClipAttention(hidden_size=192, num_heads=3)
    x_clip = torch.randn((2, 17, 192), dtype=torch.float32)
    assert torch.allclose(clip(x_clip), _clip_reference(clip, x_clip), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize(
    ("b", "h", "w", "dtype"),
    [
        (25, 14, 14, torch.bfloat16),
        (16, 14, 14, torch.bfloat16),
        (1, 64, 64, torch.bfloat16),
        (2, 64, 64, torch.bfloat16),
        (25, 14, 14, torch.float16),
        (1, 64, 64, torch.float16),
    ],
)
def test_sam_attention_npu_matches_reference(b: int, h: int, w: int, dtype: torch.dtype) -> None:
    SamAttention, _, add_rel_pos = _load_ocr_classes()
    device = torch.device("npu:0")
    torch.manual_seed(b + h)
    sam = SamAttention(embedding_dim=768, num_heads=12, input_size=(h, w)).to(device=device, dtype=dtype)
    with torch.no_grad():
        sam.rel_pos_h.normal_(0.0, 0.05)
        sam.rel_pos_w.normal_(0.0, 0.05)
        x = torch.randn((b, h, w, 768), device=device, dtype=dtype)
        got = sam(x)
        ref = _sam_reference(sam, x, add_rel_pos)
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    assert (got.float() - ref.float()).abs().max().item() <= tol


@pytest.mark.skipif(not _has_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize(
    ("bsz", "seqlen", "dtype"),
    [
        (1, 257, torch.bfloat16),
        (4, 257, torch.bfloat16),
        (6, 257, torch.bfloat16),
        (1, 1025, torch.bfloat16),
        (2, 1025, torch.bfloat16),
        (4, 257, torch.float16),
    ],
)
def test_clip_attention_npu_matches_reference(bsz: int, seqlen: int, dtype: torch.dtype) -> None:
    _, ClipAttention, _ = _load_ocr_classes()
    device = torch.device("npu:0")
    torch.manual_seed(bsz + seqlen)
    clip = ClipAttention(hidden_size=1024, num_heads=16).to(device=device, dtype=dtype)
    with torch.no_grad():
        x = torch.randn((bsz, seqlen, 1024), device=device, dtype=dtype)
        got = clip(x)
        ref = _clip_reference(clip, x)
    tol = 1e-2 if dtype == torch.bfloat16 else 5e-3
    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    assert (got.float() - ref.float()).abs().max().item() <= tol
