# Copyright 2026 The xLLM Authors.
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

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from xllm.python import kernels
from xllm.python.layers.npu.layernorm import NpuGemmaRMSNorm
from xllm.python.model_executor.forward_context import ForwardContext, forward_context
from xllm.python.models.qwen3_5_mtp import Qwen3_5MtpModel
from xllm.python.models.qwen3_dflash2 import DFlash2CandidateSelector


def _dummy_mtp_stub(device: torch.device) -> Qwen3_5MtpModel:
    model = Qwen3_5MtpModel.__new__(Qwen3_5MtpModel)
    torch.nn.Module.__init__(model)
    model.cfg = SimpleNamespace(rms_norm_eps=1e-6)
    model.pre_fc_norm_embedding = NpuGemmaRMSNorm(16, 1e-6, dtype=torch.bfloat16, device=device)
    model.pre_fc_norm_hidden = NpuGemmaRMSNorm(16, 1e-6, dtype=torch.bfloat16, device=device)
    model._eh_norm_weight_cache = None
    return model


def test_qwen35_mtp_eh_norm_gates_on_acl_graph_and_invalidates_weight_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _dummy_mtp_stub(torch.device("cpu"))
    with torch.no_grad():
        model.pre_fc_norm_embedding.weight.fill_(0.25)
        model.pre_fc_norm_hidden.weight.fill_(-0.5)

    e_eff, h_eff = model._fused_eh_weights()
    torch.testing.assert_close(e_eff, torch.full((16,), 1.25, dtype=torch.bfloat16))
    torch.testing.assert_close(h_eff, torch.full((16,), 0.5, dtype=torch.bfloat16))
    assert model._fused_eh_weights()[0].data_ptr() == e_eff.data_ptr()

    with torch.no_grad():
        model.pre_fc_norm_embedding.weight.fill_(0.75)
    e_eff_updated, _ = model._fused_eh_weights()
    torch.testing.assert_close(e_eff_updated, torch.full((16,), 1.75, dtype=torch.bfloat16))

    fused_mock = MagicMock()
    monkeypatch.setattr(kernels, "fused_eh_norm", fused_mock, raising=False)
    monkeypatch.setattr(kernels, "gemma_rms_norm", lambda x, w, eps: x * (1.0 + w), raising=False)
    emb = torch.ones(2, 16, dtype=torch.bfloat16)
    hid = torch.full((2, 16), 2.0, dtype=torch.bfloat16)
    out = model._fuse_eh_inputs(emb, hid)
    fused_mock.assert_not_called()
    assert out.shape == (2, 32)


def test_dflash2_selector_matmul_matches_einsum_reference() -> None:
    torch.manual_seed(0)
    selector = DFlash2CandidateSelector(
        hidden_size=32, rank=16, vocab_size=64, top_k=8, dtype=torch.float32, device=torch.device("cpu")
    )
    hidden = torch.randn(3, 5, 32)
    unary_logits = torch.randn(3, 5, 64)
    anchors = torch.tensor([1, 7, 15], dtype=torch.long)

    cand_ids, scores = selector(hidden, unary_logits, anchors)

    values, expected_ids = torch.topk(unary_logits, 8, dim=-1)
    h = selector.hidden_projection(hidden)
    succ = torch.nn.functional.embedding(expected_ids, selector.successor_codebook)
    pred_ids = torch.cat((anchors.view(-1, 1, 1).expand(-1, 1, 8), expected_ids[:, :-1]), dim=1)
    pred = torch.nn.functional.embedding(pred_ids, selector.predecessor_codebook)
    expected_scores = values.unsqueeze(2) + torch.einsum("blpr,blcr->blpc", pred * h.unsqueeze(2), succ)

    torch.testing.assert_close(cand_ids, expected_ids)
    torch.testing.assert_close(scores, expected_scores, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="requires Ascend NPU")
def test_qwen35_mtp_and_dflash2_selector_on_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch_npu

    from xllm.python.kernels_npu.triton.eh_norm import fused_eh_norm

    device = torch.device("npu:0")
    torch.manual_seed(42)

    model = _dummy_mtp_stub(device)
    with torch.no_grad():
        model.pre_fc_norm_embedding.weight.uniform_(-0.2, 0.2)
        model.pre_fc_norm_hidden.weight.uniform_(-0.2, 0.2)
    monkeypatch.setattr(kernels, "fused_eh_norm", fused_eh_norm, raising=False)
    monkeypatch.setattr(
        kernels,
        "gemma_rms_norm",
        lambda x, w, eps: torch_npu.npu_rms_norm(x, (w.float() + 1.0).to(w.dtype), eps)[0],
        raising=False,
    )

    emb = torch.randn(4, 16, dtype=torch.bfloat16, device=device)
    hid = torch.randn(4, 16, dtype=torch.bfloat16, device=device)
    eager_ctx = ForwardContext(
        attention_backend=None, device=device, metadata=SimpleNamespace(), layer_caches=[], execution_state=None
    )
    graph_ctx = ForwardContext(
        attention_backend=None,
        device=device,
        metadata=SimpleNamespace(),
        layer_caches=[],
        execution_state=SimpleNamespace(),
    )
    with forward_context(eager_ctx):
        ref = model._fuse_eh_inputs(emb, hid)
    with forward_context(graph_ctx):
        got = model._fuse_eh_inputs(emb, hid)
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

    selector = DFlash2CandidateSelector(
        hidden_size=64, rank=32, vocab_size=128, top_k=16, dtype=torch.bfloat16, device=device
    )
    h_in = torch.randn(4, 8, 64, dtype=torch.bfloat16, device=device)
    logits = torch.randn(4, 8, 128, dtype=torch.bfloat16, device=device)
    anchors = torch.tensor([0, 3, 9, 17], dtype=torch.long, device=device)
    cand_ids, scores = selector(h_in, logits, anchors)
    vals, exp_ids = torch.topk(logits, 16, dim=-1)
    proj = selector.hidden_projection(h_in)
    succ = torch.nn.functional.embedding(exp_ids, selector.successor_codebook)
    pred_ids = torch.cat((anchors.view(-1, 1, 1).expand(-1, 1, 16), exp_ids[:, :-1]), dim=1)
    pred = torch.nn.functional.embedding(pred_ids, selector.predecessor_codebook)
    exp_scores = vals.float().unsqueeze(2) + torch.einsum("blpr,blcr->blpc", pred * proj.unsqueeze(2), succ)
    torch.testing.assert_close(cand_ids, exp_ids)
    torch.testing.assert_close(scores, exp_scores, rtol=0.0, atol=0.0)
