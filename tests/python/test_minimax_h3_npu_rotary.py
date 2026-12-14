# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Parity tests for native npu_rotary_mul fast path in MiniMax-H3 _apply_rotary."""

from __future__ import annotations

import importlib.util
import sys
import types

import pytest
import torch
import torch.nn.functional as F


def _load_apply_rotary():
    if "diffusers" not in sys.modules and importlib.util.find_spec("diffusers") is None:
        # Allow running pure-PyTorch/NPU unit tests when optional diffusers is absent.
        diffusers_mod = types.ModuleType("diffusers")
        diffusers_mod.MiniMaxH3Transformer3DModel = type("MiniMaxH3Transformer3DModel", (), {})
        models_mod = types.ModuleType("diffusers.models")
        trans_mod = types.ModuleType("diffusers.models.transformers")
        h3_mod = types.ModuleType("diffusers.models.transformers.transformer_minimax_h3")
        for attr in (
            "MiniMaxH3Attention",
            "MiniMaxH3RotaryPosEmbed",
            "MiniMaxH3TransformerBlock",
            "_VideoGeometry",
        ):
            setattr(h3_mod, attr, type(attr, (), {}))
        sys.modules.setdefault("diffusers", diffusers_mod)
        sys.modules.setdefault("diffusers.models", models_mod)
        sys.modules.setdefault("diffusers.models.transformers", trans_mod)
        sys.modules.setdefault("diffusers.models.transformers.transformer_minimax_h3", h3_mod)

    from xllm.python.dit.models.transformers.minimax_h3 import _apply_rotary

    return _apply_rotary


def _ref_apply_rotary(states: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = rotary
    rotary_dims = cos.size(-1)
    first, second = states[..., :rotary_dims].chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    position = states[..., :rotary_dims] * cos[None, :, None] + rotated * sin[None, :, None]
    return torch.cat((position, states[..., rotary_dims:]), dim=-1)


def test_minimax_h3_rotary_cpu_fallback() -> None:
    apply_rotary = _load_apply_rotary()
    torch.manual_seed(0)
    x = torch.randn(1, 32, 4, 128, dtype=torch.float32)
    cos = torch.randn(32, 96, dtype=torch.float32)
    sin = torch.randn(32, 96, dtype=torch.float32)
    assert torch.equal(apply_rotary(x, (cos, sin)), _ref_apply_rotary(x, (cos, sin)))


def test_minimax_h3_rotary_npu_parity() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    apply_rotary = _load_apply_rotary()
    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for rotary_dims in (64, 96, 128):
            x = torch.randn(1, 256, 14, 128, dtype=dtype, device="npu")
            cos = torch.randn(256, rotary_dims, dtype=dtype, device="npu")
            sin = torch.randn(256, rotary_dims, dtype=dtype, device="npu")
            out = apply_rotary(x, (cos, sin))
            ref = _ref_apply_rotary(x, (cos, sin))
            assert out.shape == ref.shape and out.dtype == ref.dtype
            cos_sim = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
            assert cos_sim > 0.9999, f"dtype={dtype} rd={rotary_dims} cos={cos_sim}"
            if rotary_dims < 128:
                assert torch.equal(out[..., rotary_dims:], x[..., rotary_dims:])

    x_bf16 = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16, device="npu")
    cos_fp32 = torch.randn(16, 96, dtype=torch.float32, device="npu")
    sin_fp32 = torch.randn(16, 96, dtype=torch.float32, device="npu")
    out_mixed = apply_rotary(x_bf16, (cos_fp32, sin_fp32))
    assert out_mixed.dtype == torch.float32
