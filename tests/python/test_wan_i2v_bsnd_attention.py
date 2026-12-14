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
"""Parity tests for zero-transpose BSND npu_fusion_attention in Wan2.1-I2V."""

from __future__ import annotations

import importlib.util
import sys
import types

import pytest
import torch
import torch.nn.functional as F


def _load_wan_attention():
    if "diffusers" not in sys.modules and importlib.util.find_spec("diffusers") is None:
        diffusers_mod = types.ModuleType("diffusers")
        diffusers_mod.WanTransformer3DModel = type("WanTransformer3DModel", (), {})
        models_mod = types.ModuleType("diffusers.models")
        outputs_mod = types.ModuleType("diffusers.models.modeling_outputs")
        outputs_mod.Transformer2DModelOutput = type("Transformer2DModelOutput", (), {})
        trans_mod = types.ModuleType("diffusers.models.transformers")
        wan_mod = types.ModuleType("diffusers.models.transformers.transformer_wan")
        for attr in ("WanAttention", "WanRotaryPosEmbed", "WanTransformerBlock"):
            setattr(wan_mod, attr, type(attr, (), {}))
        sys.modules.setdefault("diffusers", diffusers_mod)
        sys.modules.setdefault("diffusers.models", models_mod)
        sys.modules.setdefault("diffusers.models.modeling_outputs", outputs_mod)
        sys.modules.setdefault("diffusers.models.transformers", trans_mod)
        sys.modules.setdefault("diffusers.models.transformers.transformer_wan", wan_mod)

    from xllm.python.dit.models.transformers.wan_i2v import _attention

    return _attention


def test_wan_i2v_bsnd_npu_fusion_attention_parity() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    wan_attention = _load_wan_attention()
    torch.manual_seed(0)
    for heads, sq, sk, live_rows in [
        (40, 2048, 512, None),
        (40, 1024, 257, None),
        (40, 1024, 1024, 960),
        (10, 1024, 1024, None),
    ]:
        q = torch.randn(1, sq, heads, 128, dtype=torch.bfloat16, device="npu")
        k = torch.randn(1, sk, heads, 128, dtype=torch.bfloat16, device="npu")
        v = torch.randn(1, sk, heads, 128, dtype=torch.bfloat16, device="npu")
        out = wan_attention(q, k, v, live_rows=live_rows)

        q_ref = q[:, :live_rows] if live_rows is not None else q
        k_ref = k[:, :live_rows] if live_rows is not None else k
        v_ref = v[:, :live_rows] if live_rows is not None else v
        ref = torch.ops.npu.npu_fusion_attention(
            q_ref.transpose(1, 2),
            k_ref.transpose(1, 2),
            v_ref.transpose(1, 2),
            head_num=heads,
            input_layout="BNSD",
            scale=128**-0.5,
            pre_tockens=65535,
            next_tockens=65535,
        )[0].transpose(1, 2)
        if live_rows is not None:
            ref = F.pad(ref, (0, 0, 0, 0, 0, sq - live_rows))
        assert out.shape == ref.shape and out.dtype == ref.dtype
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.9999, f"H={heads} Sq={sq} Sk={sk} cos={cos}"
