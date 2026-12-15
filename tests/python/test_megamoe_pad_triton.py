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
import torch.nn.functional as F


def _load_triton_module():
    path = Path(__file__).resolve().parents[2] / "xllm/python/kernels_npu/triton/megamoe_pad.py"
    spec = importlib.util.spec_from_file_location("megamoe_pad_standalone", path)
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


def _ref_pad(hs: torch.Tensor, tw: torch.Tensor, ti: torch.Tensor, cap: int):
    pad = cap - hs.shape[0]
    return (
        F.pad(hs, (0, 0, 0, pad)),
        F.pad(tw.to(torch.float32), (0, 0, 0, pad)),
        F.pad(ti.to(torch.int32), (0, 0, 0, pad)),
    )


def test_triton_megamoe_pad_cpu_and_unpadded_fallback() -> None:
    mod = _load_triton_module()
    hs = torch.randn((4, 64), dtype=torch.bfloat16)
    tw = torch.rand((4, 8), dtype=torch.bfloat16)
    ti = torch.randint(0, 64, (4, 8), dtype=torch.int64)
    assert mod.triton_megamoe_pad_owner_inputs(hs, tw, ti, 16, force_enable=True) is None
    assert mod.triton_megamoe_pad_owner_inputs(hs, tw, ti, 4, force_enable=True) is None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_triton_megamoe_pad_npu_bit_exact_and_graph() -> None:
    mod = _load_triton_module()
    device = torch.device("npu")

    # Eager mode without force_enable must return None (gated strictly to NPUGraph capture).
    hs_e = torch.randn((4, 4096), dtype=torch.bfloat16, device=device)
    tw_e = torch.rand((4, 10), dtype=torch.bfloat16, device=device)
    ti_e = torch.randint(0, 512, (4, 10), dtype=torch.int64, device=device)
    assert mod.triton_megamoe_pad_owner_inputs(hs_e, tw_e, ti_e, 16) is None

    # Equal capacity (unpadded) must always return None even inside graph/force_enable.
    assert mod.triton_megamoe_pad_owner_inputs(hs_e, tw_e, ti_e, 4, force_enable=True) is None

    # Bit-exact verification across Qwen3.5 MoE geometries, weight dtypes, and index dtypes.
    torch.manual_seed(17)
    for t_real, t_cap, hidden, top_k, w_dtype, i_dtype in (
        (1, 8, 4096, 10, torch.bfloat16, torch.int64),
        (12, 32, 4096, 8, torch.float32, torch.int32),
        (37, 64, 5120, 10, torch.float16, torch.int64),
        (128, 256, 4096, 10, torch.bfloat16, torch.int64),
    ):
        hs = torch.randn((t_real, hidden), dtype=torch.bfloat16, device=device)
        tw = torch.rand((t_real, top_k), dtype=w_dtype, device=device)
        ti = torch.randint(0, 512, (t_real, top_k), dtype=i_dtype, device=device)
        rh, rw, ri = _ref_pad(hs, tw, ti, t_cap)
        out = mod.triton_megamoe_pad_owner_inputs(hs, tw, ti, t_cap, force_enable=True)
        assert out is not None
        th, tw_o, ti_o = out
        assert torch.equal(th, rh)
        assert torch.equal(tw_o, rw)
        assert torch.equal(ti_o, ri)

    # Real NPUGraph capture/replay: default force_enable=False activates automatically!
    hs_g = torch.randn((16, 4096), dtype=torch.bfloat16, device=device)
    tw_g = torch.rand((16, 10), dtype=torch.bfloat16, device=device)
    ti_g = torch.randint(0, 512, (16, 10), dtype=torch.int64, device=device)
    rh_g, rw_g, ri_g = _ref_pad(hs_g, tw_g, ti_g, 64)
    # Warmup compile outside graph.
    _ = mod.triton_megamoe_pad_owner_inputs(hs_g, tw_g, ti_g, 64, force_enable=True)
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        g_out = mod.triton_megamoe_pad_owner_inputs(hs_g, tw_g, ti_g, 64)
    assert g_out is not None
    g.replay()
    torch.npu.synchronize()
    gh, gw, gi = g_out
    assert torch.equal(gh, rh_g)
    assert torch.equal(gw, rw_g)
    assert torch.equal(gi, ri_g)
    del g
