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
"""Unit tests for graph-scoped AuxHiddenCapture persistence."""

from __future__ import annotations

import torch

from xllm.python.model_executor.forward_context import (
    needs_persistent_aux_capture,
    persistent_aux_capture,
)
from xllm.python.models.aux_hidden_capture import AuxHiddenCapture


def test_eager_forward_keeps_aux_buffer_transient_even_when_persistent_enabled() -> None:
    capture = AuxHiddenCapture((1, 3), persistent_buffer=True)
    assert not needs_persistent_aux_capture()

    hidden = torch.randn(4, 16)
    buf1 = capture.create_buffer(hidden)
    assert buf1 is not None
    assert buf1.shape == (4, 32)
    assert capture.buffer is None
    assert capture.persistent_buffer_for(4) is None

    capture.capture_layer(1, hidden, None, buf1)
    capture.capture_layer(3, hidden * 2, None, buf1)
    out = capture.finalize(hidden, buf1)
    assert isinstance(out, tuple)
    assert out[0] is hidden
    assert out[1] is buf1
    torch.testing.assert_close(out[1][:, :16], hidden)
    torch.testing.assert_close(out[1][:, 16:], hidden * 2)


def test_persistent_aux_capture_context_reuses_fixed_address_by_row_count() -> None:
    capture = AuxHiddenCapture((0, 2), persistent_buffer=True)

    with persistent_aux_capture():
        assert needs_persistent_aux_capture()
        h4 = torch.randn(4, 8)
        b4_first = capture.create_buffer(h4)
        assert b4_first is not None
        assert capture.buffer is b4_first
        assert capture.persistent_buffer_for(4) is b4_first
        assert capture.finalize(h4, b4_first) is h4

        # Interleaved 1-row forward must not overwrite lookup for 4-row graph.
        h1 = torch.randn(1, 8)
        b1 = capture.create_buffer(h1)
        assert b1 is not None
        assert capture.buffer is b1
        assert capture.persistent_buffer_for(1) is b1
        assert capture.persistent_buffer_for(4) is b4_first

        b4_second = capture.create_buffer(h4)
        assert b4_second is b4_first

    assert not needs_persistent_aux_capture()
    # Subsequent eager prefill returns transient buffer and does not retain it.
    h8 = torch.randn(8, 8)
    b8 = capture.create_buffer(h8)
    assert b8 is not None
    assert capture.persistent_buffer_for(8) is None
    out = capture.finalize(h8, b8)
    assert isinstance(out, tuple) and out[1] is b8
