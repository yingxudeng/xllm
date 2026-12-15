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

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


def _load_triton_module():
    path = Path(__file__).resolve().parents[2] / "xllm/python/kernels_npu/triton/dit_pack_hidden.py"
    spec = importlib.util.spec_from_file_location("dit_pack_hidden_standalone", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def test_triton_pack_local_modalities_cpu_fallback() -> None:
    mod = _load_triton_module()
    t = torch.randn((1, 4, 64), dtype=torch.bfloat16)
    v = torch.randn((1, 8, 64), dtype=torch.bfloat16)
    a = torch.randn((1, 4, 64), dtype=torch.bfloat16)
    ti = torch.arange(0, 4, dtype=torch.int64)
    vi = torch.arange(4, 12, dtype=torch.int64)
    ai = torch.arange(12, 16, dtype=torch.int64)
    assert mod.triton_pack_local_modalities(t, ti, v, vi, a, ai, 0, 16, 16) is None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_triton_pack_local_modalities_npu_bit_exact() -> None:
    mod = _load_triton_module()
    device = torch.device("npu")

    # Small tensor (<2 MiB) returns None.
    ts = torch.randn((1, 16, 512), dtype=torch.bfloat16, device=device)
    vs = torch.randn((1, 32, 512), dtype=torch.bfloat16, device=device)
    as_ = torch.randn((1, 16, 512), dtype=torch.bfloat16, device=device)
    assert (
        mod.triton_pack_local_modalities(
            ts,
            torch.arange(0, 16, dtype=torch.int64, device=device),
            vs,
            torch.arange(16, 48, dtype=torch.int64, device=device),
            as_,
            torch.arange(48, 64, dtype=torch.int64, device=device),
            0,
            64,
            64,
        )
        is None
    )

    # Bit-exact verification across SP=1, SP=4 shards (first/middle/last with zero padding), BF16/FP16, int32/int64.
    torch.manual_seed(53)
    for n_t, n_v, n_a, pad, sp, rank, hidden, dtype, idx_dtype in (
        (128, 2048, 256, 32, 1, 0, 3072, torch.bfloat16, torch.int64),
        (256, 4096, 512, 64, 4, 2, 3072, torch.bfloat16, torch.int32),
        (256, 4096, 512, 64, 4, 3, 4096, torch.float16, torch.int64),
        (0, 2048, 0, 64, 2, 1, 3072, torch.bfloat16, torch.int64),
    ):
        total = n_t + n_v + n_a + pad
        rows = total // sp
        start = rank * rows
        perm = torch.randperm(n_t + n_v + n_a, device=device).to(idx_dtype).contiguous()
        ti = perm[:n_t].contiguous()
        vi = perm[n_t : n_t + n_v].contiguous()
        ai = perm[n_t + n_v :].contiguous()
        text = torch.randn((1, n_t, hidden), dtype=dtype, device=device)
        vid = torch.randn((1, n_v, hidden), dtype=dtype, device=device)
        aud = torch.randn((1, n_a, hidden), dtype=dtype, device=device)

        ref = text.new_zeros((1, total, hidden))
        if n_t:
            ref.index_copy_(1, ti.to(torch.int64), text)
        if n_v:
            ref.index_copy_(1, vi.to(torch.int64), vid)
        if n_a:
            ref.index_copy_(1, ai.to(torch.int64), aud)
        ref_local = ref.narrow(1, start, rows)

        out = mod.triton_pack_local_modalities(text, ti, vid, vi, aud, ai, start, rows, total)
        assert out is not None and out.shape == ref_local.shape and out.is_contiguous()
        assert torch.equal(out, ref_local)
