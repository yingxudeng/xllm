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

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from xllm.python.models.deepseek_v41 import DeepseekV41Attention


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _make_dummy_attn(device: torch.device, hidden: int, head_dim: int, n_heads: int = 64) -> DeepseekV41Attention:
    attn = object.__new__(DeepseekV41Attention)
    nn.Module.__init__(attn)
    attn.mode = types.SimpleNamespace(compress_ratio=4)
    attn.cmp_wkv = nn.Linear(hidden, head_dim, bias=False, dtype=torch.float32, device=device)
    attn.cmp_wgate = nn.Linear(hidden, head_dim, bias=False, dtype=torch.float32, device=device)
    indexer = types.SimpleNamespace(
        head_dim=128,
        n_heads=n_heads,
        weights_proj=nn.Linear(hidden, n_heads, bias=False, dtype=torch.bfloat16, device=device),
    )
    attn.indexer = indexer
    with torch.no_grad():
        nn.init.normal_(attn.cmp_wkv.weight, std=0.02)
        nn.init.normal_(attn.cmp_wgate.weight, std=0.02)
        nn.init.normal_(indexer.weights_proj.weight, std=0.02)
    return attn


def test_cpu_fallback_parity() -> None:
    torch.manual_seed(0)
    attn = _make_dummy_attn(torch.device("cpu"), hidden=64, head_dim=32, n_heads=8)
    x = torch.randn(128, 64, dtype=torch.bfloat16)
    kv, gate = attn.compress_kv_score(x)
    assert torch.equal(kv, attn.cmp_wkv(x.float()))
    assert gate is not None and torch.equal(gate, attn.cmp_wgate(x.float()))

    w = attn.indexer_weights(x)
    scale = 128**-0.5 * 8**-0.5
    assert torch.equal(w, attn.indexer.weights_proj(x) * scale)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_npu_fused_compressor_gating_and_prescaled_weights_parity() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(42)
    attn = _make_dummy_attn(device, hidden=5120, head_dim=512, n_heads=64)

    # Small batch (< 64) stays on separate GEMMs (cache not built).
    x_small = torch.randn(8, 5120, dtype=torch.bfloat16, device=device)
    kv_s, gate_s = attn.compress_kv_score(x_small)
    assert getattr(attn, "_cmp_wkv_wgate_cache", None) is None
    assert torch.equal(kv_s, attn.cmp_wkv(x_small.float()))
    assert gate_s is not None and torch.equal(gate_s, attn.cmp_wgate(x_small.float()))

    # Large batch (>= 64) uses fused FP32 GEMM and matches reference within FP32 ULP tolerance.
    x_large = torch.randn(256, 5120, dtype=torch.bfloat16, device=device)
    kv_l, gate_l = attn.compress_kv_score(x_large)
    assert getattr(attn, "_cmp_wkv_wgate_cache", None) is not None
    assert (kv_l - attn.cmp_wkv(x_large.float())).abs().max().item() <= 1e-4
    assert gate_l is not None and (gate_l - attn.cmp_wgate(x_large.float())).abs().max().item() <= 1e-4

    # In-place weight mutation invalidates fused cache.
    with torch.no_grad():
        attn.cmp_wkv.weight.mul_(2.0)
    kv_l2, _ = attn.compress_kv_score(x_large)
    assert (kv_l2 - attn.cmp_wkv(x_large.float())).abs().max().item() <= 1e-4

    # Pre-scaled indexer weights parity and mutation invalidation.
    scale = 128**-0.5 * 64**-0.5
    ref_w = attn.indexer.weights_proj(x_large) * scale
    opt_w = attn.indexer_weights(x_large)
    cos = torch.nn.functional.cosine_similarity(ref_w.float().flatten(), opt_w.float().flatten(), dim=0).item()
    assert cos >= 0.99998

    with torch.no_grad():
        attn.indexer.weights_proj.weight.mul_(-1.0)
    opt_w_neg = attn.indexer_weights(x_large)
    assert torch.equal(opt_w_neg, -opt_w)
