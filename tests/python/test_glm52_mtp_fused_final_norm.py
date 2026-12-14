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
"""Parity tests for fused final add+RMSNorm in GLM-5.2/5.3 MTP."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from xllm.python.layers import RMSNorm
from xllm.python.models.glm5_2_mtp import Glm52MtpModel


def _make_stub_model(
    hidden_size: int,
    *,
    dtype: torch.dtype,
    device: str,
    attn_dp_shard: bool = False,
    cp_context: object | None = None,
) -> Glm52MtpModel:
    model = object.__new__(Glm52MtpModel)
    torch.nn.Module.__init__(model)
    model.cfg = SimpleNamespace(
        enable_attn_dp_weight_sharding=attn_dp_shard,
        index_share_for_mtp_iteration=False,
    )
    model.norm = RMSNorm(hidden_size, 1e-6, dtype=dtype, device=torch.device(device))
    model._final_norm_fused = False
    model._cp_context = lambda: cp_context  # type: ignore[method-assign]
    return model


def test_glm52_mtp_final_norm_cpu_fallback() -> None:
    torch.manual_seed(0)
    model = _make_stub_model(128, dtype=torch.float32, device="cpu")
    h = torch.randn(4, 128)
    r = torch.randn(4, 128)
    rec = model._recurrent_hidden(h, r)
    assert model._final_norm_fused is False
    out, _, _ = model._format_mtp_output(rec, None)
    ref = model.norm(h + r)
    assert torch.equal(out, ref)


def test_glm52_mtp_final_norm_npu_parity_and_gating() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        model = _make_stub_model(6144, dtype=dtype, device="npu")
        # Decode/verify buckets <= 512 fuse add + RMSNorm
        for num_tokens in (1, 8, 64, 512):
            h = torch.randn(num_tokens, 6144, dtype=dtype, device="npu")
            r = torch.randn(num_tokens, 6144, dtype=dtype, device="npu")
            rec = model._recurrent_hidden(h, r)
            assert model._final_norm_fused is True
            out, _, _ = model._format_mtp_output(rec, None)
            assert model._final_norm_fused is False
            ref = model.norm(h + r)
            cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
            assert cos > 0.9999, f"dtype={dtype} T={num_tokens} cos={cos}"

        # Large prefill > 512 falls back to unfused path
        h_big = torch.randn(513, 6144, dtype=dtype, device="npu")
        r_big = torch.randn(513, 6144, dtype=dtype, device="npu")
        rec_big = model._recurrent_hidden(h_big, r_big)
        assert model._final_norm_fused is False
        out_big, _, _ = model._format_mtp_output(rec_big, None)
        assert torch.equal(out_big, model.norm(h_big + r_big))

    # CP active must not fuse before cp_merge_rows
    model_cp = _make_stub_model(128, dtype=torch.bfloat16, device="npu", cp_context=object())
    h_cp = torch.randn(4, 128, dtype=torch.bfloat16, device="npu")
    r_cp = torch.randn(4, 128, dtype=torch.bfloat16, device="npu")
    model_cp._recurrent_hidden(h_cp, r_cp)
    assert model_cp._final_norm_fused is False
