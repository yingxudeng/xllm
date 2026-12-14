"""Tests for GLM-5.3-Flash VL fused gate_up GEMM and Ascend Triton clamped SwiGLU."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.models.glm5_next_vl import Glm5NextVisionConfig, VisionMLP


def _ref_vision_mlp(mlp: VisionMLP, x: torch.Tensor) -> torch.Tensor:
    gate = F.linear(x, mlp.gate_proj.weight, mlp.gate_proj.bias)
    up = F.linear(x, mlp.up_proj.weight, mlp.up_proj.bias)
    gate = gate.clamp(min=None, max=mlp.swiglu_limit)
    up = up.clamp(min=-mlp.swiglu_limit, max=mlp.swiglu_limit)
    return F.linear(mlp.act_fn(gate) * up, mlp.down_proj.weight, mlp.down_proj.bias)


def test_vision_mlp_cpu_parity() -> None:
    torch.manual_seed(0)
    cfg = Glm5NextVisionConfig(hidden_size=64, intermediate_size=128, hidden_act="silu", swiglu_limit=10.0)
    mlp = VisionMLP(cfg, bias=True)
    for param in mlp.parameters():
        param.data.normal_(std=0.05)
    x = torch.randn(12, 64)
    assert torch.allclose(mlp(x), _ref_vision_mlp(mlp, x), atol=1e-5, rtol=1e-5)


def test_vision_mlp_npu_fused_gate_up_clamped_swiglu_and_storage_aliasing() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU not available")

    device = torch.device("npu:0")
    torch.manual_seed(0)
    for hidden_act in ("silu", "gelu"):
        for bias in (True, False):
            cfg = Glm5NextVisionConfig(
                hidden_size=1536,
                intermediate_size=4608,
                hidden_act=hidden_act,
                swiglu_limit=10.0,
            )
            mlp = VisionMLP(cfg, bias=bias).to(device=device, dtype=torch.bfloat16)
            for param in mlp.parameters():
                param.data.normal_(std=0.05)
            x = torch.randn(576, 1536, dtype=torch.bfloat16, device=device)
            ref = _ref_vision_mlp(mlp, x)
            got = mlp(x)
            cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
            assert cos >= 0.9999, f"act={hidden_act} bias={bias} cos={cos}"
            # Verify zero extra HBM: gate_proj and up_proj alias the packed buffer's storage.
            assert (
                mlp.gate_proj.weight.untyped_storage().data_ptr() == mlp._fused_gu_weight.untyped_storage().data_ptr()
            )
            assert mlp.up_proj.weight.untyped_storage().data_ptr() == mlp._fused_gu_weight.untyped_storage().data_ptr()
            # Verify reload invalidation when weight is overwritten in-place.
            mlp.gate_proj.weight.data.mul_(0.5)
            ref2 = _ref_vision_mlp(mlp, x)
            got2 = mlp(x)
            cos2 = F.cosine_similarity(got2.float().flatten(), ref2.float().flatten(), dim=0).item()
            assert cos2 >= 0.9999
