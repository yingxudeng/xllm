"""Tests for GLM-5.3-Flash VL VisionBlock fused npu_add_rms_norm."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.models.glm5_next_vl import Glm5NextVisionConfig, VisionBlock


def _ref_block_forward(
    block: VisionBlock,
    hidden_states: torch.Tensor,
    split_sizes: list[int],
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    h = hidden_states + block.attn(
        block.norm1(hidden_states),
        split_sizes=split_sizes,
        position_embeddings=position_embeddings,
    )
    return h + block.mlp(block.norm2(h))


def test_vision_block_cpu_parity() -> None:
    torch.manual_seed(0)
    cfg = Glm5NextVisionConfig(hidden_size=64, num_heads=4, intermediate_size=128)
    block = VisionBlock(cfg)
    for param in block.parameters():
        param.data.normal_(std=0.05)
    x = torch.randn(16, 64)
    cos = torch.ones(16, 16)
    sin = torch.zeros(16, 16)
    assert torch.allclose(block(x, [16], (cos, sin)), _ref_block_forward(block, x, [16], (cos, sin)), atol=1e-5)


def test_vision_block_npu_fused_add_rmsnorm_parity() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU not available")

    device = torch.device("npu:0")
    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        cfg = Glm5NextVisionConfig(hidden_size=256, num_heads=4, intermediate_size=512)
        block = VisionBlock(cfg).to(device=device, dtype=dtype)
        for param in block.parameters():
            param.data.normal_(std=0.05)
        block.norm1.weight.data.normal_(mean=1.0, std=0.1)
        block.norm2.weight.data.normal_(mean=1.0, std=0.1)
        x = torch.randn(64, 256, dtype=dtype, device=device)
        cos = torch.randn(64, 64, dtype=torch.float32, device=device)
        sin = torch.randn(64, 64, dtype=torch.float32, device=device)
        got = block(x, [32, 32], (cos, sin))
        ref = _ref_block_forward(block, x, [32, 32], (cos, sin))
        cos_sim = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos_sim >= 0.9999, f"{dtype} cos={cos_sim}"
