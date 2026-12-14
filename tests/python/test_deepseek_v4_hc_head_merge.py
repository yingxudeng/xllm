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

import pytest
import torch

from xllm.python import kernels
from xllm.python.models.deepseek_v4 import _HC_HEAD_FN_CACHE, _hc_head_merge


def _reference_hc_head_merge(
    hidden: torch.Tensor,
    hc_head_fn: torch.Tensor,
    hc_head_base: torch.Tensor,
    hc_head_scale: torch.Tensor,
    rms_norm_eps: float = 1e-6,
    hc_eps: float = 1e-6,
) -> torch.Tensor:
    hidden_float = hidden.to(torch.float32)
    flattened = hidden_float.flatten(-2, -1)
    reciprocal_rms = torch.rsqrt(flattened.pow(2).mean(-1, keepdim=True) + rms_norm_eps)
    mixes = torch.matmul(flattened, hc_head_fn.transpose(0, 1))
    weights = torch.sigmoid(mixes * reciprocal_rms * hc_head_scale + hc_head_base) + hc_eps
    return (weights.unsqueeze(-1) * hidden_float).sum(-2).to(hidden.dtype)


def test_hc_head_merge_cpu_matches_reference() -> None:
    torch.manual_seed(0)
    cfg = SimpleNamespace(rms_norm_eps=1e-6, hc_eps=1e-6)
    hidden = torch.randn(8, 4, 64, dtype=torch.bfloat16)
    hc_fn = torch.randn(4, 256, dtype=torch.float32) * 0.02
    hc_base = torch.randn(4, dtype=torch.float32) * 0.02
    hc_scale = torch.tensor([0.1], dtype=torch.float32)
    got = _hc_head_merge(hidden, hc_fn, hc_base, hc_scale, cfg)
    ref = _reference_hc_head_merge(hidden, hc_fn, hc_base, hc_scale)
    assert torch.equal(got, ref)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="requires Ascend NPU")
def test_hc_head_merge_npu_matches_reference_and_tracks_weight_version(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch_npu

    device = torch.device("npu:0")
    torch.manual_seed(0)
    cfg = SimpleNamespace(rms_norm_eps=1e-6, hc_eps=1e-6)
    monkeypatch.setattr(kernels, "rms_norm", lambda x, w, eps: torch_npu.npu_rms_norm(x, w, eps)[0], raising=False)

    hidden = torch.randn(16, 4, 512, dtype=torch.bfloat16, device=device)
    hc_fn = torch.randn(4, 2048, dtype=torch.float32, device=device) * 0.02
    hc_base = torch.randn(4, dtype=torch.float32, device=device) * 0.02
    hc_scale = torch.tensor([0.1], dtype=torch.float32, device=device)

    got = _hc_head_merge(hidden, hc_fn, hc_base, hc_scale, cfg)
    ref = _reference_hc_head_merge(hidden, hc_fn, hc_base, hc_scale)
    cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.9999

    # Mutate hc_fn in-place and confirm cached BF16 weight refreshes cleanly.
    _HC_HEAD_FN_CACHE.clear()
    _ = _hc_head_merge(hidden, hc_fn, hc_base, hc_scale, cfg)
    with torch.no_grad():
        hc_fn.mul_(-2.0)
    got2 = _hc_head_merge(hidden, hc_fn, hc_base, hc_scale, cfg)
    ref2 = _reference_hc_head_merge(hidden, hc_fn, hc_base, hc_scale)
    cos2 = torch.nn.functional.cosine_similarity(got2.float().flatten(), ref2.float().flatten(), dim=0).item()
    assert cos2 > 0.9999
