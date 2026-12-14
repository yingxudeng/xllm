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

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xllm.python import kernels
from xllm.python.models.qwen3_dflash import DFlashQwen3Config, DFlashQwen3Model


def _make_model(device: torch.device, dtype: torch.dtype) -> DFlashQwen3Model:
    cfg = DFlashQwen3Config(
        hidden_size=64,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        intermediate_size=128,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        vocab_size=128,
        dtype=dtype,
    )
    model = DFlashQwen3Model(cfg, device)
    model.fc.load_weight(torch.randn(64, 64, dtype=dtype, device=device) * 0.02, tp_rank=0)
    with torch.no_grad():
        for param in model.parameters():
            torch.nn.init.normal_(param, std=0.02)
        for layer in model.layers:
            layer.self_attn.k_norm.weight.uniform_(0.8, 1.2)
    model._build_context_kv_buffers()
    return model


def _reference_context_kv(
    model: DFlashQwen3Model,
    target_hidden: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    projected_hidden = model.hidden_norm(model.fc(target_hidden))
    all_kv = torch.nn.functional.linear(projected_hidden, model._fused_kv_weight, model._fused_kv_bias)
    num_context = projected_hidden.size(0)
    num_kv_heads = model.layers[0].self_attn.num_kv_heads
    all_kv = all_kv.view(num_context, model.cfg.n_layers, 2, num_kv_heads, model.cfg.head_dim).permute(2, 1, 0, 3, 4)
    keys_fp32 = all_kv[0].float()
    variance = keys_fp32.pow(2).mean(dim=-1, keepdim=True)
    keys = (keys_fp32 * torch.rsqrt(variance + model.cfg.rms_norm_eps) * model._k_norm_weights).to(all_kv.dtype)
    flat_keys = keys.reshape(model.cfg.n_layers * num_context, num_kv_heads, model.cfg.head_dim)
    repeated_positions = positions.to(torch.long).repeat(model.cfg.n_layers)
    cos_sin = model.rotary.cos_sin_cache.index_select(0, repeated_positions)
    cos_half, sin_half = cos_sin.chunk(2, dim=-1)
    cos = torch.cat((cos_half, cos_half), dim=-1).unsqueeze(1)
    sin = torch.cat((sin_half, sin_half), dim=-1).unsqueeze(1)
    first, second = flat_keys.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    all_keys = (flat_keys * cos + rotated * sin).view_as(keys)
    return all_keys.contiguous(), all_kv[1].contiguous()


def test_write_context_kv_broadcast_rope_matches_reference_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    model = _make_model(torch.device("cpu"), torch.float32)
    hidden = torch.randn(12, 64, dtype=torch.float32)
    positions = torch.arange(3, 15, dtype=torch.int32)
    ref_k, ref_v = _reference_context_kv(model, hidden, positions)

    written_k: list[torch.Tensor] = []
    written_v: list[torch.Tensor] = []
    monkeypatch.setattr(
        "xllm.python.models.qwen3_dflash.reshape_paged_cache",
        lambda slots, k, v, kc, vc: (written_k.append(k.clone()), written_v.append(v.clone())),
    )
    caches = [SimpleNamespace(key=torch.empty(1), value=torch.empty(1)) for _ in range(model.cfg.n_layers)]
    model.write_context_kv(hidden, positions, torch.arange(12, dtype=torch.int32), caches, None)
    assert torch.equal(torch.stack(written_k, dim=0), ref_k)
    assert torch.equal(torch.stack(written_v, dim=0), ref_v)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="requires Ascend NPU")
def test_write_context_kv_fused_npu_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch_npu

    device = torch.device("npu:0")
    torch.manual_seed(0)
    model = _make_model(device, torch.bfloat16)
    hidden = torch.randn(16, 64, dtype=torch.bfloat16, device=device)
    positions = torch.arange(5, 21, dtype=torch.int32, device=device)
    ref_k, ref_v = _reference_context_kv(model, hidden, positions)

    monkeypatch.setattr(
        kernels,
        "rms_norm",
        lambda x, w, eps: torch_npu.npu_rms_norm(x, w, eps)[0],
        raising=False,
    )
    monkeypatch.setattr(kernels, "vision_rotary_mul", torch_npu.npu_rotary_mul, raising=False)

    written_k: list[torch.Tensor] = []
    written_v: list[torch.Tensor] = []
    monkeypatch.setattr(
        "xllm.python.models.qwen3_dflash.reshape_paged_cache",
        lambda slots, k, v, kc, vc: (written_k.append(k.clone()), written_v.append(v.clone())),
    )
    caches = [
        SimpleNamespace(key=torch.empty(1, device=device), value=torch.empty(1, device=device))
        for _ in range(model.cfg.n_layers)
    ]
    model.write_context_kv(hidden, positions, torch.arange(16, dtype=torch.int32, device=device), caches, None)

    got_k = torch.stack(written_k, dim=0)
    got_v = torch.stack(written_v, dim=0)
    assert torch.equal(got_v, ref_v)
    cos = torch.nn.functional.cosine_similarity(got_k.float().flatten(), ref_k.float().flatten(), dim=0).item()
    assert cos > 0.9999
