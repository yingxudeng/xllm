"""Tests for DeepSeek-V4.1 Ascend Triton FP8 Engram embedding lookup."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xllm.python.models.deepseek_v41_engram import (
    ENGRAM_STORAGE_FP8,
    EngramEmbedding,
    _e4m3_to_float,
    ue8m0_to_scale,
)


def _ref_local_block_fp8(emb: EngramEmbedding, indices: torch.Tensor) -> torch.Tensor:
    num_tokens = indices.shape[0]
    local_cols = indices[:, emb.head_start : emb.head_start + emb.part_n_hash_cols]
    if local_cols.size(1) < emb.part_n_hash_cols:
        local_cols = F.pad(local_cols, (0, emb.part_n_hash_cols - local_cols.size(1)))
    owned = (local_cols >= emb.vocab_start) & (local_cols < emb.vocab_end)
    local = (local_cols - emb.vocab_start).clamp(0, emb.part_num_embeddings - 1)
    flat = local.reshape(-1).to(torch.int64)
    payload = emb.weight.index_select(0, flat)
    scale = emb.weight_scale.index_select(0, flat)
    values = _e4m3_to_float(payload)
    scale = ue8m0_to_scale(scale, validate=False).repeat_interleave(emb.quant_block, dim=-1)
    rows = (values * scale).to(torch.bfloat16).view(num_tokens, emb.part_n_hash_cols, emb.dim)
    return torch.where(owned.unsqueeze(-1), rows, torch.zeros_like(rows))


def test_engram_fp8_lookup_cpu_fallback() -> None:
    torch.manual_seed(0)
    head_sizes = (16, 16, 16, 16)
    emb = EngramEmbedding(
        num_embeddings=sum(head_sizes),
        dim=128,
        head_sizes=head_sizes,
        quant_block=32,
        tp_size=2,
        tp_rank=1,
        device=torch.device("cpu"),
        storage=ENGRAM_STORAGE_FP8,
    )
    emb.weight.data.copy_(torch.randint(0, 127, emb.weight.shape, dtype=torch.uint8))
    emb.weight_scale.data.copy_(torch.randint(115, 135, emb.weight_scale.shape, dtype=torch.uint8))
    indices = torch.randint(0, 64, (4, 4), dtype=torch.int32)
    assert torch.equal(emb._local_block(indices), _ref_local_block_fp8(emb, indices))


def test_engram_fp8_lookup_npu_triton_parity_and_edge_cases() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU not available")

    device = torch.device("npu:0")
    torch.manual_seed(3)
    head_sizes = (128, 128, 128, 128, 128)
    for tp_rank in (0, 1):
        emb = EngramEmbedding(
            num_embeddings=sum(head_sizes),
            dim=128,
            head_sizes=head_sizes,
            quant_block=32,
            tp_size=2,
            tp_rank=tp_rank,
            device=device,
            storage=ENGRAM_STORAGE_FP8,
        )
        emb.weight.data.copy_(torch.randint(0, 127, emb.weight.shape, dtype=torch.uint8, device=device))
        emb.weight.data[0, 0] = 0x80
        emb.weight_scale.data.copy_(torch.randint(115, 135, emb.weight_scale.shape, dtype=torch.uint8, device=device))
        emb.weight_scale.data[0, 0] = 0

        for num_tokens in (0, 1, 17, 64):
            indices = torch.randint(
                0, sum(head_sizes) + 32, (num_tokens, len(head_sizes)), dtype=torch.int32, device=device
            )
            if num_tokens > 0:
                indices[0, :] = emb.vocab_start
            got = emb._local_block(indices)
            ref = _ref_local_block_fp8(emb, indices)
            assert torch.equal(got.view(torch.uint16), ref.view(torch.uint16))

    emb_np2 = EngramEmbedding(
        num_embeddings=64,
        dim=96,
        head_sizes=(32, 32),
        quant_block=32,
        tp_size=1,
        tp_rank=0,
        device=device,
        storage=ENGRAM_STORAGE_FP8,
    )
    emb_np2.weight.data.copy_(torch.randint(0, 127, emb_np2.weight.shape, dtype=torch.uint8, device=device))
    emb_np2.weight_scale.data.copy_(
        torch.randint(115, 135, emb_np2.weight_scale.shape, dtype=torch.uint8, device=device)
    )
    indices_np2 = torch.randint(0, 64, (4, 2), dtype=torch.int32, device=device)
    assert torch.equal(emb_np2._local_block(indices_np2), _ref_local_block_fp8(emb_np2, indices_np2))
