"""Tests for DeepSeek-V4 MTP ACLGraph fused eh_norm optimization."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn

from xllm.python.layers.layernorm import RMSNorm
from xllm.python.models import deepseek_v4_mtp as ds4_mtp


def _make_stub_mtp_layer(hidden_size: int, device: torch.device) -> ds4_mtp.DeepseekV4MtpLayer:
    layer = object.__new__(ds4_mtp.DeepseekV4MtpLayer)
    nn.Module.__init__(layer)
    layer.cfg = SimpleNamespace(hidden_size=hidden_size, hc_mult=4, rms_norm_eps=1e-6)
    layer.enorm = RMSNorm(hidden_size, 1e-6, dtype=torch.bfloat16, device=device)
    layer.hnorm = RMSNorm(hidden_size, 1e-6, dtype=torch.bfloat16, device=device)
    layer.e_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.bfloat16, device=device)
    layer.h_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.bfloat16, device=device)
    layer.hc_head_fn = nn.Parameter(torch.zeros(4, 4 * hidden_size, dtype=torch.float32, device=device))
    layer.hc_head_base = nn.Parameter(torch.zeros(4, dtype=torch.float32, device=device))
    layer.hc_head_scale = nn.Parameter(torch.ones(1, dtype=torch.float32, device=device))
    return layer


def test_mtp_layer_eager_skips_fused_eh_norm() -> None:
    torch.manual_seed(0)
    layer = _make_stub_mtp_layer(64, torch.device("cpu"))
    e = torch.randn(4, 64, dtype=torch.bfloat16)
    h = torch.randn(4, 64, dtype=torch.bfloat16)
    with (
        mock.patch.object(ds4_mtp.DeepseekV4DecoderLayer, "forward", side_effect=lambda x, ids=None: x),
        mock.patch.object(ds4_mtp, "_hc_head_merge", side_effect=lambda x, *a: x[:, 0]),
        mock.patch.object(ds4_mtp.kernels, "fused_eh_norm") as spy,
    ):
        merged, full = layer.forward(e, h)
    spy.assert_not_called()
    assert merged.shape == (4, 64) and full.shape == (4, 4, 64)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_mtp_layer_npu_acl_graph_fused_eh_norm_parity() -> None:
    from xllm.python.kernels_npu.triton.eh_norm import fused_eh_norm

    device = torch.device("npu:0")
    torch.manual_seed(42)
    hidden_size = 7168
    layer = _make_stub_mtp_layer(hidden_size, device)
    e = torch.randn(8, hidden_size, dtype=torch.bfloat16, device=device)
    h = torch.randn(8, hidden_size, dtype=torch.bfloat16, device=device)

    with (
        mock.patch.object(ds4_mtp.DeepseekV4DecoderLayer, "forward", side_effect=lambda x, ids=None: x),
        mock.patch.object(ds4_mtp, "_hc_head_merge", side_effect=lambda x, *a: x[:, 0]),
        mock.patch.object(ds4_mtp.kernels, "fused_eh_norm", side_effect=fused_eh_norm),
    ):
        with mock.patch.object(ds4_mtp, "in_acl_graph", return_value=False):
            ref_m, ref_f = layer.forward(e, h)
        with mock.patch.object(ds4_mtp, "in_acl_graph", return_value=True):
            got_m, got_f = layer.forward(e, h)

    assert torch.allclose(got_m, ref_m, atol=2e-2, rtol=1e-2)
    assert torch.allclose(got_f, ref_f, atol=2e-2, rtol=1e-2)
