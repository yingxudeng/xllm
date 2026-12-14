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

"""Unit tests for Phi-3 fused NPU Q/K rotary fast paths."""

from __future__ import annotations

import pytest
import torch

from xllm.python.layers import apply_rotary_half, gather_half_rope_cos_sin
from xllm.python.models.phi3 import Phi3Attention, Phi3Config, Phi3Model


class _CaptureAttention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.last_qk: tuple[torch.Tensor, torch.Tensor] | None = None

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        del v
        self.last_qk = (q, k)
        return q


def _make_cfg(head_dim: int, num_heads: int, num_kv_heads: int, dtype: torch.dtype) -> Phi3Config:
    return Phi3Config(
        hidden_size=num_heads * head_dim,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        intermediate_size=num_heads * head_dim * 2,
        num_hidden_layers=1,
        vocab_size=64,
        max_position_embeddings=256,
        dtype=dtype,
    )


def _reference_qk_rotary(
    attn: Phi3Attention,
    hidden: torch.Tensor,
    half_cos: torch.Tensor,
    half_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    qkv = attn.qkv_proj(hidden)
    num_tokens = qkv.size(0)
    q = qkv[:, : attn.q_size].view(num_tokens, attn.num_heads, attn.head_dim)
    k = qkv[:, attn.q_size : attn.q_size + attn.kv_size].view(num_tokens, attn.num_kv_heads, attn.head_dim)
    q = apply_rotary_half(q, half_cos, half_sin).reshape(num_tokens, attn.q_size)
    k = apply_rotary_half(k, half_cos, half_sin).reshape(num_tokens, attn.kv_size)
    return q, k


def test_phi3_cpu_falls_back_to_half_rope() -> None:
    cfg = _make_cfg(head_dim=96, num_heads=4, num_kv_heads=2, dtype=torch.float32)
    device = torch.device("cpu")
    model = Phi3Model(cfg, device)
    assert not model._use_full_rope
    attn = model.layers[0].self_attn
    torch.nn.init.normal_(attn.qkv_proj.weight, std=0.05)
    assert not attn._use_fused_qk_rope
    assert not attn._use_npu_rotary_mul

    capture = _CaptureAttention()
    attn.attn = capture  # type: ignore[assignment]
    hidden = torch.randn(5, cfg.hidden_size, dtype=cfg.dtype)
    positions = torch.tensor([0, 3, 7, 12, 25], dtype=torch.int64)
    half_cos, half_sin = gather_half_rope_cos_sin(model.rotary.cos_sin_cache, positions)
    q_ref, k_ref = _reference_qk_rotary(attn, hidden, half_cos, half_sin)
    _ = attn(hidden, half_cos, half_sin)
    assert capture.last_qk is not None
    assert torch.equal(capture.last_qk[0], q_ref)
    assert torch.equal(capture.last_qk[1], k_ref)


def test_phi3_npu_fused_qk_rotary_matches_reference() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU not available")

    device = torch.device("npu:0")
    for head_dim, num_heads, num_kv_heads, expect_fused_qk in (
        (96, 8, 8, False),  # Phi-3-mini head_dim=96 -> npu_rotary_mul
        (128, 8, 2, True),  # Phi-4 / GQA head_dim=128 -> kernels.apply_qk_rotary
        (64, 4, 4, True),
    ):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            cfg = _make_cfg(head_dim, num_heads, num_kv_heads, dtype)
            model = Phi3Model(cfg, device)
            assert model._use_full_rope
            attn = model.layers[0].self_attn
            torch.nn.init.normal_(attn.qkv_proj.weight, std=0.05)
            assert attn._use_fused_qk_rope is expect_fused_qk
            assert attn._use_npu_rotary_mul is (not expect_fused_qk)

            capture = _CaptureAttention()
            attn.attn = capture  # type: ignore[assignment]

            for num_tokens in (0, 1, 7, 64):
                hidden = torch.randn(num_tokens, cfg.hidden_size, device=device, dtype=dtype)
                positions = torch.arange(num_tokens, device=device, dtype=torch.int64)
                half_cos, half_sin = gather_half_rope_cos_sin(model.rotary.cos_sin_cache, positions)
                full_cos = torch.cat((half_cos, half_cos), dim=-1).view(1, num_tokens, 1, head_dim)
                full_sin = torch.cat((half_sin, half_sin), dim=-1).view(1, num_tokens, 1, head_dim)
                q_ref, k_ref = _reference_qk_rotary(attn, hidden, half_cos, half_sin)

                capture.last_qk = None
                _ = attn(hidden, full_cos, full_sin)
                assert capture.last_qk is not None
                q_got, k_got = capture.last_qk
                assert q_got.is_contiguous() and k_got.is_contiguous()
                if num_tokens == 0:
                    assert q_got.shape == q_ref.shape and k_got.shape == k_ref.shape
                else:
                    atol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
                    rtol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
                    torch.testing.assert_close(q_got, q_ref, atol=atol, rtol=rtol)
                    torch.testing.assert_close(k_got, k_ref, atol=atol, rtol=rtol)

                # Direct caller passing half_cos/half_sin must still work seamlessly.
                capture.last_qk = None
                _ = attn(hidden, half_cos, half_sin)
                assert capture.last_qk is not None
                torch.testing.assert_close(capture.last_qk[0], q_ref, atol=0.0, rtol=0.0)
                torch.testing.assert_close(capture.last_qk[1], k_ref, atol=0.0, rtol=0.0)
