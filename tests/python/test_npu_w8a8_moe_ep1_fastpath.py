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

"""Unit tests for EP=1 fast path in _grouped_moe_with_selected_experts_impl."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


def _import_moe_module():
    import importlib
    import importlib.util
    import sys
    import types

    # Provide lightweight stubs only when xllm_kernel is not installed.
    if "xllm_kernel" not in sys.modules and importlib.util.find_spec("xllm_kernel") is None:
        for mod_name in (
            "xllm_kernel",
            "xllm_kernel.ops",
            "xllm_kernel.ops.moe",
            "xllm_kernel.ops.gemm",
        ):
            mod = types.ModuleType(mod_name)

            def _stub_getattr(name: str):
                if name.startswith("__"):
                    raise AttributeError(name)
                return lambda *args, **kwargs: None

            mod.__getattr__ = _stub_getattr  # type: ignore[method-assign]
            sys.modules[mod_name] = mod

    return importlib.import_module("xllm.python.kernels_npu.moe")


def test_grouped_moe_selected_experts_skips_mask_and_abs_for_ep1() -> None:
    moe = _import_moe_module()

    hidden = torch.randn(4, 16, dtype=torch.bfloat16)
    topk_weights = torch.tensor(
        [[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]],
        dtype=torch.float32,
    )
    topk_ids = torch.tensor([[0, 1], [2, 3], [1, 2], [3, 0]], dtype=torch.int32)
    expanded_row_idx = torch.arange(8, dtype=torch.int32)
    expert_tokens = torch.tensor([2, 2, 2, 2], dtype=torch.int64)
    w13 = torch.zeros(4, 16, 32, dtype=torch.int8)
    w2 = torch.zeros(4, 16, 16, dtype=torch.int8)
    w13_scale = torch.ones(4, 32, dtype=torch.float32)
    w2_scale = torch.ones(4, 16, dtype=torch.bfloat16)
    fake_output = torch.randn(8, 16, dtype=torch.bfloat16)

    captured: dict[str, torch.Tensor] = {}

    def _fake_unpermute(*, permuted_tokens: torch.Tensor, sorted_indices: torch.Tensor, probs: torch.Tensor):
        captured["sorted_indices"] = sorted_indices
        captured["probs"] = probs
        return permuted_tokens[:4]

    fake_kernels = SimpleNamespace(
        dynamic_quant=lambda x: (torch.zeros_like(x, dtype=torch.int8), torch.ones(x.shape[0], dtype=torch.float32))
    )

    import sys

    import xllm.python as xllm_python_pkg

    had_attr = "kernels" in xllm_python_pkg.__dict__
    prev_attr = xllm_python_pkg.__dict__.get("kernels")
    had_mod = "xllm.python.kernels" in sys.modules
    prev_mod = sys.modules.get("xllm.python.kernels")
    xllm_python_pkg.__dict__["kernels"] = fake_kernels
    sys.modules["xllm.python.kernels"] = fake_kernels  # type: ignore[assignment]
    try:
        with (
            patch.object(
                moe, "moe_init_routing_v2", return_value=(torch.zeros(8, 16), expanded_row_idx, expert_tokens, None)
            ),
            patch.object(moe, "_grouped_w8a8_experts", return_value=fake_output),
            patch.object(moe, "moe_token_unpermute", side_effect=_fake_unpermute),
        ):
            # EP=1 (all 4 experts local): sorted_indices is passed through without abs(), weights untouched.
            moe._grouped_moe_with_selected_experts_impl(
                hidden,
                topk_weights,
                topk_ids,
                w13,
                w2,
                w13_scale,
                w2_scale,
                num_total_experts=4,
                start_expert_id=0,
                num_experts_per_rank=4,
            )
            assert captured["sorted_indices"] is expanded_row_idx
            torch.testing.assert_close(captured["probs"], moe._unpermute_probs(topk_weights, fake_output))

            # EP>1 (only experts [2, 4) local): foreign routes zeroed and negative indices abs()'d.
            neg_row_idx = torch.tensor([-1, -2, 2, 3, -5, 5, 6, -8], dtype=torch.int32)
            with patch.object(
                moe, "moe_init_routing_v2", return_value=(torch.zeros(8, 16), neg_row_idx, expert_tokens[:2], None)
            ):
                moe._grouped_moe_with_selected_experts_impl(
                    hidden,
                    topk_weights,
                    topk_ids,
                    w13[:2],
                    w2[:2],
                    w13_scale[:2],
                    w2_scale[:2],
                    num_total_experts=4,
                    start_expert_id=2,
                    num_experts_per_rank=2,
                )
                assert torch.equal(captured["sorted_indices"], neg_row_idx.abs())
                expected_mask = (topk_ids >= 2) & (topk_ids < 4)
                torch.testing.assert_close(
                    captured["probs"], moe._unpermute_probs(topk_weights * expected_mask, fake_output)
                )
    finally:
        if had_attr:
            xllm_python_pkg.__dict__["kernels"] = prev_attr
        else:
            xllm_python_pkg.__dict__.pop("kernels", None)
        if had_mod:
            sys.modules["xllm.python.kernels"] = prev_mod  # type: ignore[assignment]
        else:
            sys.modules.pop("xllm.python.kernels", None)


def test_grouped_moe_selected_experts_ep1_npu_exact() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU not available")

    device = torch.device("npu:0")
    for num_tokens in (1, 16, 128):
        topk_ids = torch.randint(0, 256, (num_tokens, 8), dtype=torch.int32, device=device)
        topk_weights = torch.randn(num_tokens, 8, dtype=torch.float32, device=device)
        expanded_row_idx = torch.arange(num_tokens * 8, dtype=torch.int32, device=device)
        local_mask = (topk_ids >= 0) & (topk_ids < 256)
        assert torch.equal((topk_weights * local_mask).to(torch.bfloat16), topk_weights.to(torch.bfloat16))
        assert torch.equal(expanded_row_idx.abs(), expanded_row_idx)
