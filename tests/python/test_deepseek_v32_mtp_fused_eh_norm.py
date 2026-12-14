"""Tests for DeepSeek-V3.2 / GLM-5.2 MTP ACLGraph-gated fused_eh_norm."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from xllm.python.layers.layernorm import RMSNorm
from xllm.python.models import deepseek_v32_mtp


class _StubMtp:
    def __init__(self, hidden_size: int, dtype: torch.dtype, device: torch.device) -> None:
        self.cfg = SimpleNamespace(rms_norm_eps=1e-6)
        self.enorm = RMSNorm(hidden_size, 1e-6, dtype, device)
        self.hnorm = RMSNorm(hidden_size, 1e-6, dtype, device)
        self.enable_rot = False
        self.embed_tokens = lambda ids: self._emb
        self.eh_proj = lambda x: x
        self.layers = []
        self._reuse_topk_by_layer = ()

    def _cp_context(self):
        return None

    def _prepare_token_hidden(self, h, _pos):
        return h

    def _prepare_layer_inputs(self, h, _pos, _cp):
        return h, (), None

    def _recurrent_hidden(self, h, _res):
        return h

    def _format_mtp_output(self, h, _topk):
        return h


def test_deepseek_v32_mtp_fused_eh_norm_gating() -> None:
    stub = _StubMtp(64, torch.float32, torch.device("cpu"))
    stub._emb = torch.randn(4, 64)
    carried = torch.randn(4, 64)
    ids = torch.zeros(4, dtype=torch.long)
    pos = torch.arange(4, dtype=torch.long)

    called = False

    def _fake_fused(*_args):
        nonlocal called
        called = True
        return torch.zeros(4, 128)

    with (
        patch.object(deepseek_v32_mtp.kernels, "fused_eh_norm", _fake_fused, create=True),
        patch.object(deepseek_v32_mtp, "in_acl_graph", return_value=True),
    ):
        out = deepseek_v32_mtp.DeepseekV32MtpModel.forward(stub, ids, pos, carried)
    assert not called
    expected = torch.cat((stub.enorm(stub._emb), stub.hnorm(carried)), dim=-1)
    assert torch.allclose(out, expected, atol=1e-5, rtol=1e-5)


def test_deepseek_v32_mtp_fused_eh_norm_npu_parity_and_bucket_bounds() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU not available")
    fused_fn = getattr(deepseek_v32_mtp.kernels, "fused_eh_norm", None)
    if fused_fn is None:
        pytest.skip("fused_eh_norm kernel not registered")

    device = torch.device("npu:0")
    torch.manual_seed(0)
    hidden_size = 7168
    stub = _StubMtp(hidden_size, torch.bfloat16, device)
    stub.enorm.weight.data.normal_(mean=1.0, std=0.1)
    stub.hnorm.weight.data.normal_(mean=1.0, std=0.1)

    for num_tokens, in_graph, expect_fused in (
        (8, False, False),
        (8, True, True),
        (512, True, True),
        (513, True, False),
    ):
        stub._emb = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
        carried = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
        ids = torch.zeros(num_tokens, dtype=torch.long, device=device)
        pos = torch.arange(num_tokens, dtype=torch.long, device=device)
        calls = 0

        def _spy(*args):
            nonlocal calls
            calls += 1
            return fused_fn(*args)

        with (
            patch.object(deepseek_v32_mtp.kernels, "fused_eh_norm", _spy, create=True),
            patch.object(deepseek_v32_mtp, "in_acl_graph", return_value=in_graph),
        ):
            got = deepseek_v32_mtp.DeepseekV32MtpModel.forward(stub, ids, pos, carried)
        assert calls == (1 if expect_fused else 0)
        ref = torch.cat((stub.enorm(stub._emb), stub.hnorm(carried)), dim=-1)
        cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos >= 0.99995
