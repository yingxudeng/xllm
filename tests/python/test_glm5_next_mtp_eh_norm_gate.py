"""Tests for GLM-5.3-Flash MTP ACLGraph gating of fused_eh_norm."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn

from xllm.python.layers.layernorm import RMSNorm
from xllm.python.models import glm5_next_mtp as glm_mtp


class _NoOpLayer(nn.Module):
    def forward(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        return hidden_states


def _make_stub_mtp_model(hidden_size: int, device: torch.device) -> glm_mtp.Glm5NextMtpModel:
    model = object.__new__(glm_mtp.Glm5NextMtpModel)
    nn.Module.__init__(model)
    model.cfg = SimpleNamespace(hidden_size=hidden_size)
    model.embed_tokens = nn.Embedding(32, hidden_size, dtype=torch.bfloat16, device=device)
    model.enorm = RMSNorm(hidden_size, 1e-5, dtype=torch.bfloat16, device=device)
    model.hnorm = RMSNorm(hidden_size, 1e-5, dtype=torch.bfloat16, device=device)
    model.eh_proj = nn.Linear(2 * hidden_size, hidden_size, bias=False, dtype=torch.bfloat16, device=device)
    model.layers = nn.ModuleList([_NoOpLayer()])
    model.norm = RMSNorm(hidden_size, 1e-5, dtype=torch.bfloat16, device=device)
    return model


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_glm5_mtp_eh_norm_gating_on_npu() -> None:
    from xllm.python.kernels_npu.triton.eh_norm import fused_eh_norm

    device = torch.device("npu:0")
    torch.manual_seed(42)
    hidden = 6144
    model = _make_stub_mtp_model(hidden, device)
    ids = torch.randint(0, 32, (1, 8), device=device)
    pos = torch.arange(8, device=device).unsqueeze(0)
    carried = torch.randn(1, 8, hidden, dtype=torch.bfloat16, device=device)

    calls = []

    def _spy(*args):
        calls.append(args[0].shape)
        return fused_eh_norm(*args)

    with (
        mock.patch.object(glm_mtp, "record_layer_event"),
        mock.patch.object(glm_mtp.kernels, "fused_eh_norm", side_effect=_spy),
    ):
        with mock.patch.object(glm_mtp, "in_acl_graph", return_value=False):
            out_eager = model.forward(ids, pos, carried)
        assert calls == []

        with mock.patch.object(glm_mtp, "in_acl_graph", return_value=True):
            out_graph = model.forward(ids, pos, carried)
        assert len(calls) == 1
        assert torch.allclose(out_graph, out_eager, atol=2e-2, rtol=1e-2)

        ids_big = torch.randint(0, 32, (1, 1024), device=device)
        pos_big = torch.arange(1024, device=device).unsqueeze(0)
        carried_big = torch.randn(1, 1024, hidden, dtype=torch.bfloat16, device=device)
        with mock.patch.object(glm_mtp, "in_acl_graph", return_value=True):
            _ = model.forward(ids_big, pos_big, carried_big)
        assert len(calls) == 1
