"""Tests for fused wk + weights_proj + index_kpool_compress_gate projection in Glm5NextIndexer."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python.models import glm5_next


def _make_indexer(
    hidden_size: int,
    head_dim: int,
    n_heads: int,
    *,
    compress: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> glm5_next.Glm5NextIndexer:
    idx = object.__new__(glm5_next.Glm5NextIndexer)
    nn.Module.__init__(idx)
    idx.n_heads = n_heads
    idx.head_dim = head_dim
    idx.index_kpool = 4
    idx.index_kpool_compress = compress
    idx.wk = nn.Linear(hidden_size, head_dim, bias=False, dtype=dtype, device=device)
    idx.k_norm = nn.LayerNorm(head_dim, eps=1e-6, dtype=dtype, device=device)
    idx.weights_proj = nn.Linear(hidden_size, n_heads, bias=False, dtype=dtype, device=device)
    idx.register_buffer("_wk_weights_weight", None, persistent=False)
    idx.register_buffer("_wk_weights_gate_weight", None, persistent=False)
    idx.index_kpool_compress_gate = nn.Parameter(torch.randn(head_dim, hidden_size, dtype=dtype, device=device) * 0.02)
    return idx


def _verify_parity(device: torch.device, hidden_size: int, dtype: torch.dtype) -> None:
    torch.manual_seed(7)
    idx = _make_indexer(hidden_size, 128, 32, compress=True, device=device, dtype=dtype)
    x = torch.randn(2, 16, hidden_size, dtype=dtype, device=device)

    ref_key = idx.wk(x)
    ref_weights = idx.weights_proj(x)
    ref_raw_k = idx.k_norm(ref_key)
    ref_gate = F.linear(x, idx.index_kpool_compress_gate)

    idx.process_weights_after_loading()
    assert idx._wk_weights_gate_weight is not None
    assert idx._wk_weights_gate_weight.shape == (128 + 32 + 128, hidden_size)
    # Zero extra HBM: all sub-weights share storage with the packed buffer.
    base_ptr = idx._wk_weights_gate_weight.untyped_storage().data_ptr()
    assert idx._wk_weights_weight.untyped_storage().data_ptr() == base_ptr
    assert idx.wk.weight.untyped_storage().data_ptr() == base_ptr
    assert idx.weights_proj.weight.untyped_storage().data_ptr() == base_ptr
    assert idx.index_kpool_compress_gate.untyped_storage().data_ptr() == base_ptr

    key, weights, gate = idx._project_key_weights_and_gate(x)
    raw_k = idx.k_norm(key)

    for got, ref in ((key, ref_key), (weights, ref_weights), (raw_k, ref_raw_k), (gate, ref_gate)):
        cos_sim = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos_sim >= 0.99999
        assert torch.allclose(got, ref, atol=2e-2, rtol=2e-2)

    # Non-compressed mode keeps packing only wk + weights_proj.
    idx_plain = _make_indexer(hidden_size, 128, 32, compress=False, device=device, dtype=dtype)
    idx_plain.process_weights_after_loading()
    assert idx_plain._wk_weights_gate_weight is None
    assert idx_plain._wk_weights_weight is not None
    assert idx_plain._wk_weights_weight.shape == (128 + 32, hidden_size)


def test_glm5_next_indexer_fused_gate_cpu() -> None:
    _verify_parity(torch.device("cpu"), hidden_size=256, dtype=torch.bfloat16)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_glm5_next_indexer_fused_gate_npu() -> None:
    _verify_parity(torch.device("npu:0"), hidden_size=6144, dtype=torch.bfloat16)
