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

import pytest
import torch
import torch.nn.functional as F

from xllm.python import kernels
from xllm.python.models.deepseek_v41 import (
    _V41_HC_FN_CACHE,
    DeepseekV41HyperConnection,
    _hc_split_sinkhorn,
)


def _make_hc() -> DeepseekV41HyperConnection:
    hc = DeepseekV41HyperConnection.__new__(DeepseekV41HyperConnection)
    torch.nn.Module.__init__(hc)
    hc.hc_mult = 4
    hc.sinkhorn_iters = 20
    hc.norm_eps = 1e-6
    hc.hc_eps = 1e-6
    return hc


def _reference_hc_mixes(
    hc: DeepseekV41HyperConnection,
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flattened = x.flatten(-2).float()
    rsqrt = torch.rsqrt(flattened.square().mean(-1, keepdim=True) + hc.norm_eps)
    mixes = F.linear(flattened, hc_fn) * rsqrt
    return _hc_split_sinkhorn(mixes, hc_scale, hc_base, hc.hc_mult, hc.sinkhorn_iters, hc.hc_eps)


def test_v41_hc_mixes_cpu_matches_reference() -> None:
    torch.manual_seed(0)
    hc = _make_hc()
    x = torch.randn(8, 4, 64, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 256, dtype=torch.float32) * 0.02
    hc_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32) * 0.02
    got = hc.hc_mixes(x, hc_fn, hc_scale, hc_base)
    ref = _reference_hc_mixes(hc, x, hc_fn, hc_scale, hc_base)
    for g, r in zip(got, ref, strict=True):
        assert torch.equal(g, r)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="requires Ascend NPU")
def test_v41_hc_mixes_npu_matches_reference_and_tracks_version(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch_npu

    device = torch.device("npu:0")
    torch.manual_seed(0)
    hc = _make_hc()
    monkeypatch.setattr(kernels, "rms_norm", lambda t, w, eps: torch_npu.npu_rms_norm(t, w, eps)[0], raising=False)

    x = torch.randn(16, 4, 512, dtype=torch.bfloat16, device=device)
    hc_fn = torch.randn(24, 2048, dtype=torch.float32, device=device) * 0.02
    hc_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    hc_base = torch.randn(24, dtype=torch.float32, device=device) * 0.02

    got = hc.hc_mixes(x, hc_fn, hc_scale, hc_base)
    ref = _reference_hc_mixes(hc, x, hc_fn, hc_scale, hc_base)
    for g, r in zip(got, ref, strict=True):
        cos = torch.nn.functional.cosine_similarity(g.float().flatten(), r.float().flatten(), dim=0).item()
        assert cos > 0.9999

    _V41_HC_FN_CACHE.clear()
    _ = hc.hc_mixes(x, hc_fn, hc_scale, hc_base)
    with torch.no_grad():
        hc_fn.mul_(-1.5)
    got2 = hc.hc_mixes(x, hc_fn, hc_scale, hc_base)
    ref2 = _reference_hc_mixes(hc, x, hc_fn, hc_scale, hc_base)
    for g, r in zip(got2, ref2, strict=True):
        cos = torch.nn.functional.cosine_similarity(g.float().flatten(), r.float().flatten(), dim=0).item()
        assert cos > 0.9999
