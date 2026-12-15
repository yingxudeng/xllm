# Copyright 2026 The xLLM Authors. All Rights Reserved.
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
# ==============================================================================
"""Tests for NPU grouped-matmul eager dispatch in Glm5NextExperts."""

from __future__ import annotations

import sys
import types

import pytest
import torch
import torch.nn.functional as F


def _npu_device() -> torch.device:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("NPU unavailable")
    return torch.device(f"npu:{torch_npu.npu.current_device()}")


def _load_glm5_next_experts_classes():
    import xllm.python as xllm_py

    if not getattr(xllm_py, "_RUNTIME_INITIALIZED", False):
        if "xllm.python.kernels" not in sys.modules:
            fake_kernels = types.ModuleType("xllm.python.kernels")
            sys.modules["xllm.python.kernels"] = fake_kernels
            xllm_py.kernels = fake_kernels
        if "xllm.python.distributed" not in sys.modules:
            fake_dist = types.ModuleType("xllm.python.distributed")
            sys.modules["xllm.python.distributed"] = fake_dist
            xllm_py.distributed = fake_dist
        xllm_py._RUNTIME_INITIALIZED = True

    from xllm.python.models.glm5_next import Glm5NextConfig, Glm5NextExperts

    return Glm5NextConfig, Glm5NextExperts


def _reference_eager(
    experts,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    n_tokens, topk = top_k_index.shape
    hidden = hidden_states.shape[-1]
    final_f32 = torch.zeros(n_tokens, topk, hidden, dtype=torch.float32, device=hidden_states.device)
    with torch.no_grad():
        mask = F.one_hot(top_k_index, num_classes=experts.num_experts).permute(2, 1, 0)
        if experts.num_local_experts != experts.num_experts:
            mask = mask[experts.local_expert_start : experts.local_expert_end]
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in hit:
        expert_idx = expert_idx[0]
        top_k_pos, token_idx = torch.where(mask[expert_idx])
        gate_up = F.linear(hidden_states[token_idx], experts.gate_up_proj[expert_idx])
        gate, up = gate_up.chunk(2, dim=-1)
        gate = gate.clamp(min=None, max=experts.swiglu_limit)
        up = up.clamp(min=-experts.swiglu_limit, max=experts.swiglu_limit)
        current = F.linear(F.silu(gate) * up, experts.down_proj[expert_idx])
        current = current * top_k_weights[token_idx, top_k_pos, None]
        final_f32[token_idx, top_k_pos] += current.float()
    return final_f32.sum(1).to(hidden_states.dtype)


def _make_experts(
    device: torch.device,
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    ep_size: int = 1,
    ep_rank: int = 0,
    dtype: torch.dtype = torch.bfloat16,
    swiglu_limit: float = 7.0,
):
    Glm5NextConfig, Glm5NextExperts = _load_glm5_next_experts_classes()
    cfg = Glm5NextConfig(
        n_routed_experts=num_experts,
        hidden_size=hidden_size,
        moe_intermediate_size=intermediate_size,
        ep_size=ep_size,
        ep_rank=ep_rank,
        swiglu_limit=swiglu_limit,
        dtype=dtype,
    )
    experts = Glm5NextExperts(cfg, dtype=dtype, device=device)
    experts.gate_up_proj.requires_grad_(False)
    experts.down_proj.requires_grad_(False)
    with torch.no_grad():
        experts.gate_up_proj.normal_(0.0, 0.02)
        experts.down_proj.normal_(0.0, 0.02)
    return experts


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 16, 128])
def test_glm53_experts_grouped_eager_tp_matches_reference(dtype: torch.dtype, num_tokens: int) -> None:
    device = _npu_device()
    torch.manual_seed(7)
    experts = _make_experts(device, num_experts=64, hidden_size=512, intermediate_size=256, dtype=dtype)
    hidden = torch.randn((num_tokens, 512), dtype=dtype, device=device)
    topk_idx = torch.stack([torch.randperm(64, device=device)[:8] for _ in range(num_tokens)])
    topk_w = F.softmax(torch.randn((num_tokens, 8), dtype=torch.float32, device=device), dim=-1)
    with torch.no_grad():
        got = experts._forward_eager(hidden, topk_idx, topk_w)
        ref = _reference_eager(experts, hidden, topk_idx, topk_w)
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    assert got.dtype == dtype
    assert torch.allclose(got, ref, atol=tol, rtol=tol)


def test_glm53_experts_grouped_eager_ep_partial_and_zero_hits() -> None:
    device = _npu_device()
    torch.manual_seed(17)
    experts = _make_experts(device, num_experts=64, hidden_size=512, intermediate_size=256, ep_size=4, ep_rank=1)
    hidden = torch.randn((32, 512), dtype=torch.bfloat16, device=device)
    topk_idx = torch.stack([torch.randperm(64, device=device)[:8] for _ in range(32)])
    topk_w = F.softmax(torch.randn((32, 8), dtype=torch.float32, device=device), dim=-1)
    with torch.no_grad():
        got = experts._forward_eager(hidden, topk_idx, topk_w)
        ref = _reference_eager(experts, hidden, topk_idx, topk_w)
    assert torch.allclose(got, ref, atol=2e-2, rtol=2e-2)

    foreign_idx = torch.randint(0, 16, (12, 8), dtype=torch.int64, device=device)
    foreign_w = F.softmax(torch.randn((12, 8), dtype=torch.float32, device=device), dim=-1)
    with torch.no_grad():
        zero_out = experts._forward_eager(hidden[:12], foreign_idx, foreign_w)
    assert torch.equal(zero_out, torch.zeros_like(zero_out))


def test_glm53_experts_grouped_eager_288_experts_and_empty() -> None:
    device = _npu_device()
    torch.manual_seed(23)
    experts = _make_experts(device, num_experts=288, hidden_size=512, intermediate_size=128)
    hidden = torch.randn((16, 512), dtype=torch.bfloat16, device=device)
    topk_idx = torch.stack([torch.randperm(288, device=device)[:8] for _ in range(16)])
    topk_w = F.softmax(torch.randn((16, 8), dtype=torch.float32, device=device), dim=-1)
    with torch.no_grad():
        got = experts._forward_eager(hidden, topk_idx, topk_w)
        ref = _reference_eager(experts, hidden, topk_idx, topk_w)
        empty = experts._forward_eager(hidden[:0], topk_idx[:0], topk_w[:0])
    assert torch.allclose(got, ref, atol=2e-2, rtol=2e-2)
    assert empty.shape == (0, 512)


def test_glm53_experts_grouped_eager_falls_back_when_grad_enabled() -> None:
    device = _npu_device()
    experts = _make_experts(device, num_experts=16, hidden_size=64, intermediate_size=32)
    hidden = torch.randn((4, 64), dtype=torch.bfloat16, device=device)
    with torch.enable_grad():
        assert not experts._can_use_npu_grouped_matmul(hidden)
