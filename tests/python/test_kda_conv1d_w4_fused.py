# Copyright 2026 The xLLM Authors. All Rights Reserved.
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
# ==============================================================================
"""Tests for the single-launch width=4 fused Triton KDA conv1d update kernel."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F


def _ref_w4(
    x: torch.Tensor,
    w: torch.Tensor,
    state: torch.Tensor,
    lengths: list[int],
    slots: list[int],
    accepted: list[int] | None,
    bias: torch.Tensor | None,
    activation: bool,
    pad_slot_id: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = torch.zeros_like(x)
    valid = torch.zeros(x.shape[0], dtype=torch.bool)
    exp_state = state.clone()
    start = 0
    for seq, (length, slot) in enumerate(zip(lengths, slots)):
        end = start + length
        if length and slot != pad_slot_id:
            offset = 0 if accepted is None else accepted[seq] - 1
            hist = state[slot, offset : offset + 3]
            win = torch.cat((hist, x[start:end]), dim=0).float()
            res = (
                F.conv1d(
                    win.t().unsqueeze(0),
                    w.float().unsqueeze(1),
                    None if bias is None else bias.float(),
                    groups=x.shape[1],
                )
                .squeeze(0)
                .t()
                .bfloat16()
            )
            out[start:end] = F.silu(res) if activation else res
            valid[start:end] = True
            rows = 3 + (length - 1 if accepted is not None else 0)
            if length >= rows:
                updated = x[end - rows : end]
            else:
                shift = length if accepted is None else 1
                prefix = state[slot, offset + shift : offset + shift + rows - length]
                updated = torch.cat((prefix, x[start:end]), dim=0)
            exp_state[slot, :rows] = updated
        start = end
    return out, exp_state, valid


def test_kda_conv1d_w4_fused_both_layouts_and_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("NPU unavailable")
    import triton.runtime.jit
    from xllm_kernel import initialize
    from xllm_kernel.ops.attention.kda import causal_conv1d_update_v2

    torch_npu.npu.init()
    initialize(device="npu", operations=("causal_conv1d_update_v2",))

    def _forbid_compile(*args, **kwargs):
        raise AssertionError("width=4 KDA conv1d compiled after startup warmup")

    monkeypatch.setattr(triton.runtime.jit.JITFunction, "_do_compile", _forbid_compile)

    device = torch.device(f"npu:{torch_npu.npu.current_device()}")
    torch.manual_seed(17)
    for row_major in (True, False):
        for dim in (17, 257, 512):
            for has_bias in (False, True):
                for activation in (False, True):
                    for spec in (False, True):
                        lengths = [2, 0, 3, 1]
                        max_q = 3
                        tokens = sum(lengths)
                        slots = [0, 3, 1, -1]
                        cap = 3 + (max_q - 1 if spec else 0) + 2
                        x = (torch.randn(tokens, dim, device=device) * 0.25).bfloat16()
                        w = (
                            (torch.randn(dim, 4, device=device) * 0.25).bfloat16()
                            if row_major
                            else (torch.randn(4, dim, device=device) * 0.25).bfloat16().t()
                        )
                        st0 = (torch.randn(5, cap, dim, device=device) * 0.25).bfloat16()
                        st = st0.clone()
                        idx = torch.tensor(slots, dtype=torch.int32, device=device)
                        qsl = torch.tensor([0, 2, 2, 5, 6], dtype=torch.int32, device=device)
                        acc = torch.tensor([1, 2, 3, 1], dtype=torch.int32, device=device) if spec else None
                        bias = (torch.randn(dim, device=device) * 0.1).bfloat16() if has_bias else None

                        out = causal_conv1d_update_v2(x, w, st, idx, qsl, max_q, acc, bias, activation, -1)
                        exp_out, exp_st, valid = _ref_w4(
                            x.cpu(),
                            w.cpu(),
                            st0.cpu(),
                            lengths,
                            slots,
                            [1, 2, 3, 1] if spec else None,
                            None if bias is None else bias.cpu(),
                            activation,
                            -1,
                        )
                        torch.testing.assert_close(out.cpu()[valid], exp_out[valid], rtol=0.016, atol=0.008)
                        assert torch.equal(st.cpu(), exp_st)

    # Dense decode with default indices and NPUGraph capture/replay on row-major [D, 4] weight.
    x_d = (torch.randn(4, 512, device=device) * 0.25).bfloat16()
    w_d = (torch.randn(512, 4, device=device) * 0.25).bfloat16()
    st_base = (torch.randn(4, 3, 512, device=device) * 0.25).bfloat16()
    st_g = st_base.clone()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_g = causal_conv1d_update_v2(x_d, w_d, st_g, activation=True)
    x_d.copy_((torch.randn_like(x_d) * 0.25).bfloat16())
    st_g.copy_(st_base)
    graph.replay()
    torch.npu.synchronize()
    exp_out, exp_st, valid = _ref_w4(x_d.cpu(), w_d.cpu(), st_base.cpu(), [1, 1, 1, 1], [0, 1, 2, 3], None, None, True)
    torch.testing.assert_close(out_g.cpu()[valid], exp_out[valid], rtol=0.016, atol=0.008)
    assert torch.equal(st_g.cpu(), exp_st)
    del graph
    torch.npu.empty_cache()
