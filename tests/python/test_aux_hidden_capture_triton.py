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
"""Regression tests for NPU Triton auxiliary hidden-state capture."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xllm.python.model_executor.forward_context import ForwardContext, forward_context
from xllm.python.models.aux_hidden_capture import AuxHiddenCapture

try:
    import torch_npu
except ImportError:
    torch_npu = None

pytestmark = pytest.mark.skipif(
    torch_npu is None or not torch.npu.is_available(),
    reason="Ascend NPU required",
)


@pytest.mark.parametrize("shape", [(1, 4096), (16, 4096), (64, 7168), (4096, 6144)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_aux_hidden_capture_eager_and_graph(shape: tuple[int, int], dtype: torch.dtype) -> None:
    torch.manual_seed(53)
    tokens, hidden_size = shape
    capture = AuxHiddenCapture((1, 10, 20, 30))
    hidden = torch.randn((tokens, hidden_size), device="npu", dtype=dtype)
    residual = torch.randn((tokens, hidden_size), device="npu", dtype=dtype)

    # Eager check (triggers Triton at large prefill add, native fallback on small batches).
    buf = capture.create_buffer(hidden)
    assert buf is not None
    buf.zero_()
    capture.capture_layer(1, hidden, None, buf)
    capture.capture_layer(20, hidden, residual, buf)
    assert torch.equal(buf[:, :hidden_size], hidden)
    assert torch.equal(buf[:, 2 * hidden_size : 3 * hidden_size], (hidden + residual))

    # ACLGraph check (in_acl_graph() True -> exercises Triton for both residual=None and residual!=None when tokens >= 4).
    buf_g = capture.create_buffer(hidden)
    assert buf_g is not None
    buf_g.zero_()
    graph = torch.npu.NPUGraph()
    ctx = ForwardContext(
        attention_backend=None,  # type: ignore[arg-type]
        device=hidden.device,
        metadata=None,  # type: ignore[arg-type]
        layer_caches=[],
        execution_state=SimpleNamespace(),  # type: ignore[arg-type]
    )
    with forward_context(ctx), torch.npu.graph(graph):
        capture.capture_layer(1, hidden, None, buf_g)
        capture.capture_layer(10, hidden, residual, buf_g)
    hidden.copy_(torch.randn_like(hidden))
    residual.copy_(torch.randn_like(residual))
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(buf_g[:, :hidden_size], hidden)
    assert torch.equal(buf_g[:, hidden_size : 2 * hidden_size], (hidden + residual))
    del graph
    torch.npu.empty_cache()
