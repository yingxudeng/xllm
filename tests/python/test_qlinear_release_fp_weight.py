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

"""Unit tests verifying QLinear releases unused FP weights when W8A8 is active."""

from __future__ import annotations

import gc
import importlib.util
import sys
import types

import pytest
import torch


def _load_qlinear_class():
    spec = importlib.util.spec_from_file_location("xllm_test_qlinear", "xllm/python/layers/qlinear.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.QLinear


class _StubW8A8Static(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, device: torch.device, row_parallel: bool = False) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.zeros((out_features, in_features), dtype=torch.int8, device=device), requires_grad=False
        )
        self.row_parallel = row_parallel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.new_zeros((x.shape[0], self.weight.shape[0]))


class _StubW8A8Dynamic(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, device: torch.device) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.zeros((out_features, in_features), dtype=torch.int8, device=device), requires_grad=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.new_zeros((x.shape[0], self.weight.shape[0]))


def _with_stub_w8a8():
    fake_ds = types.ModuleType("xllm.python.models.deepseek_v32")
    fake_ds.W8A8StaticLinear = _StubW8A8Static  # type: ignore[attr-defined]
    fake_ds.W8A8DynamicLinear = _StubW8A8Dynamic  # type: ignore[attr-defined]
    return fake_ds


def test_qlinear_releases_fp_weight_and_bias_on_w8a8_cpu() -> None:
    QLinear = _load_qlinear_class()
    prev = sys.modules.get("xllm.python.models.deepseek_v32")
    sys.modules["xllm.python.models.deepseek_v32"] = _with_stub_w8a8()
    try:
        # W8A8 path releases FP weight and bias and stays idempotent across reloads.
        q_mod = QLinear(64, 128, device=torch.device("cpu"), dtype=torch.bfloat16, kind="static", bias=True)
        assert q_mod.weight is not None and q_mod.bias is not None
        q_mod.resolve_quant(True)
        assert q_mod.use_w8a8 is True
        assert q_mod.weight is None
        assert q_mod.bias is None
        first_w8a8 = q_mod._w8a8
        assert isinstance(first_w8a8, _StubW8A8Static)
        # Re-resolving W8A8 (reload) keeps existing _w8a8 module without error.
        q_mod.resolve_quant(True)
        assert q_mod._w8a8 is first_w8a8
        out = q_mod(torch.randn(2, 64, dtype=torch.bfloat16))
        assert out.shape == (2, 128)

        # FP path retains weight & bias intact.
        fp_mod = QLinear(64, 128, device=torch.device("cpu"), dtype=torch.bfloat16, kind="dynamic", bias=True)
        fp_mod.resolve_quant(False)
        assert fp_mod.use_w8a8 is False
        assert fp_mod.weight is not None and fp_mod.bias is not None
        assert fp_mod._w8a8 is None
    finally:
        if prev is None:
            sys.modules.pop("xllm.python.models.deepseek_v32", None)
        else:
            sys.modules["xllm.python.models.deepseek_v32"] = prev


def test_qlinear_reclaims_npu_hbm_on_w8a8() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("NPU not available")

    QLinear = _load_qlinear_class()
    prev = sys.modules.get("xllm.python.models.deepseek_v32")
    sys.modules["xllm.python.models.deepseek_v32"] = _with_stub_w8a8()
    try:
        device = torch.device("npu:0")
        gc.collect()
        torch.npu.empty_cache()
        base = torch.npu.memory_allocated()
        # 4096 x 4096 bf16 = 32 MiB; int8 = 16 MiB.
        mod = QLinear(4096, 4096, device=device, dtype=torch.bfloat16, kind="dynamic")
        bf16_bytes = torch.npu.memory_allocated() - base
        assert bf16_bytes >= 32 * 1024 * 1024
        mod.resolve_quant(True)
        torch.npu.synchronize()
        w8a8_bytes = torch.npu.memory_allocated() - base
        assert mod.weight is None
        # Only int8 weight (16 MiB) remains; dead 32 MiB bf16 buffer was reclaimed.
        assert w8a8_bytes < bf16_bytes
        del mod
        gc.collect()
        torch.npu.empty_cache()
    finally:
        if prev is None:
            sys.modules.pop("xllm.python.models.deepseek_v32", None)
        else:
            sys.modules["xllm.python.models.deepseek_v32"] = prev
