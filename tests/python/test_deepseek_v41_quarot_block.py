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

"""Tests for DeepSeek-V4.1 Engram QuaRot block-diagonal compaction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from xllm.python.models.deepseek_v41_engram import (
    ENGRAM_STORAGE_INT8,
    Engram,
    EngramLayout,
    _compact_quarot_rotation,
    load_quarot_gate_unrotate,
)


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return bool(hasattr(torch, "npu") and torch.npu.is_available())


def _make_engram(hidden_size: int, hc_mult: int, gate_unrotate: torch.Tensor, device: torch.device) -> Engram:
    torch.manual_seed(42)
    layout = EngramLayout(
        layer_ids=(0,),
        num_embeddings=(300,),
        max_ngram_size=2,
        n_heads=2,
        head_dim=32,
        vocab_size=128,
        compressed_vocab_size=128,
        pad_token_id=0,
    )
    module = Engram(
        layout=layout,
        layer_hash_index=0,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        rms_norm_eps=1e-6,
        tp_size=1,
        tp_rank=0,
        dtype=torch.bfloat16,
        device=device,
        storage=ENGRAM_STORAGE_INT8,
        gate_unrotate=gate_unrotate.to(device=device, dtype=torch.float32),
    )
    with torch.no_grad():
        module.embed_tokens.weight.copy_(
            torch.randint(-64, 64, module.embed_tokens.weight.shape, dtype=torch.int8, device=device)
        )
        module.embed_tokens.weight_scale.copy_(
            torch.rand(module.embed_tokens.weight_scale.shape, dtype=torch.float32, device=device) * 0.05 + 0.01
        )
        module.wkv.weight.copy_(torch.randn(module.wkv.weight.shape, dtype=torch.bfloat16, device=device) * 0.02)
        module.q_weight.copy_(torch.randn(module.q_weight.shape, dtype=torch.bfloat16, device=device) * 0.5 + 1.0)
        module.k_weight.copy_(torch.randn(module.k_weight.shape, dtype=torch.bfloat16, device=device) * 0.5 + 1.0)
    return module


def test_compact_quarot_detects_repeated_32x32_block_and_preserves_dense() -> None:
    torch.manual_seed(0)
    block = torch.randn(32, 32, dtype=torch.float32)
    q_block_diag = torch.block_diag(*[block] * 8)
    compacted = _compact_quarot_rotation(q_block_diag)
    assert compacted.shape == (32, 32)
    assert torch.equal(compacted, block)

    # Off-diagonal perturbation must retain full dense matrix.
    q_off = q_block_diag.clone()
    q_off[0, 32] = 1e-6
    assert torch.equal(_compact_quarot_rotation(q_off), q_off)

    # Distinct diagonal blocks must retain full dense matrix.
    q_diff_diag = q_block_diag.clone()
    q_diff_diag[32, 32] += 1e-4
    assert torch.equal(_compact_quarot_rotation(q_diff_diag), q_diff_diag)

    # Non-multiple of 32 must retain full dense matrix.
    q_odd = torch.eye(48, dtype=torch.float32)
    assert torch.equal(_compact_quarot_rotation(q_odd), q_odd)


def test_load_quarot_gate_unrotate_compacts_checkpoint_and_matches_dense_engram(tmp_path: Path) -> None:
    torch.manual_seed(7)
    hidden_size = 128
    hc_mult = 4
    block = torch.linalg.qr(torch.randn(32, 32, dtype=torch.float64)).Q.float()
    q_full = torch.block_diag(*[block] * (hidden_size // 32))

    (tmp_path / "config.json").write_text(
        json.dumps({"engram_rotation_config": {"value_projection_rotated": True}}),
        encoding="utf-8",
    )
    opt_dir = tmp_path / "optional"
    opt_dir.mkdir()
    save_file({"global_rotation": q_full}, str(opt_dir / "quarot.safetensors"))

    loaded = load_quarot_gate_unrotate(str(tmp_path), torch.device("cpu"))
    assert loaded is not None
    assert loaded.shape == (32, 32)
    assert torch.equal(loaded, block.t().contiguous())

    engram_compact = _make_engram(hidden_size, hc_mult, loaded, torch.device("cpu"))
    engram_dense = _make_engram(hidden_size, hc_mult, q_full.t().contiguous(), torch.device("cpu"))

    hidden = torch.randn(5, hc_mult, hidden_size, dtype=torch.bfloat16)
    hash_ids = torch.randint(0, 32, (5, 2), dtype=torch.int64)
    hash_ids[:, 1] += 32
    token_mask = torch.tensor([True, False, True, True, False])
    out_compact = engram_compact(hidden, hash_ids, token_mask=token_mask)
    out_dense = engram_dense(hidden, hash_ids, token_mask=token_mask)
    assert torch.allclose(out_compact, out_dense, atol=1e-2, rtol=1e-2)
    assert (out_compact - out_dense).abs().max().item() <= 1e-5


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_compact_quarot_engram_parity_on_npu() -> None:
    device = torch.device("npu")
    hidden_size = 5120
    hc_mult = 4
    torch.manual_seed(11)
    block = torch.linalg.qr(torch.randn(32, 32, dtype=torch.float64)).Q.float()
    q_full = torch.block_diag(*[block] * (hidden_size // 32))

    engram_compact = _make_engram(hidden_size, hc_mult, block.t().contiguous(), device)
    engram_dense = _make_engram(hidden_size, hc_mult, q_full.t().contiguous(), device)

    hidden = torch.randn(16, hc_mult, hidden_size, dtype=torch.bfloat16, device=device)
    hash_ids = torch.randint(0, 32, (16, 2), dtype=torch.int64, device=device)
    hash_ids[:, 1] += 32
    out_compact = engram_compact(hidden, hash_ids)
    out_dense = engram_dense(hidden, hash_ids)
    cos = torch.nn.functional.cosine_similarity(
        out_compact.float().flatten(), out_dense.float().flatten(), dim=0
    ).item()
    max_err = (out_compact.float() - out_dense.float()).abs().max().item()
    assert cos > 0.999999, f"cos={cos}"
    assert max_err <= 1e-5 or torch.allclose(out_compact, out_dense, atol=1e-2, rtol=1e-2), f"max_err={max_err}"
