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
    path = Path(__file__).resolve().parents[2] / "xllm/python/kernels_npu/triton/mla_preprocess.py"
    spec = importlib.util.spec_from_file_location("mla_preprocess_standalone", path)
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


def test_triton_mla_preprocess_cpu_fallback() -> None:
    mod = _load_triton_module()
    kv = torch.randn((4, 576), dtype=torch.bfloat16)
    w = torch.ones(512, dtype=torch.bfloat16)
    cos = torch.ones((4, 1, 1, 64), dtype=torch.bfloat16)
    sin = torch.zeros((4, 1, 1, 64), dtype=torch.bfloat16)
    assert mod.triton_mla_kv_norm_interleave_rope(kv, w, cos, sin, 512, 64, 1e-6) is None
    qkv_a = torch.randn((4, 576 + 1536), dtype=torch.bfloat16)
    qw = torch.ones(1536, dtype=torch.bfloat16)
    assert mod.triton_mla_qa_rmsnorm_dynamic_quant(qkv_a, qw, 576, 1536, 1e-6, force_enable=True) is None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_triton_mla_preprocess_npu_accuracy_and_graph() -> None:
    import torch_npu

    mod = _load_triton_module()
    device = torch.device("npu")
    torch.manual_seed(41)

    # 1. KV split + RMSNorm + interleave RoPE across BF16/FP16 & T=1/17/256
    for num_tokens, dtype in ((1, torch.bfloat16), (17, torch.bfloat16), (256, torch.float16)):
        kv = torch.randn((num_tokens, 576), dtype=dtype, device=device) * 0.5
        w = (torch.randn(512, dtype=dtype, device=device) * 0.25 + 1.0).contiguous()
        angles = torch.randn((num_tokens, 32), dtype=torch.float32, device=device)
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1).view(num_tokens, 1, 1, 64).to(dtype).contiguous()
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1).view(num_tokens, 1, 1, 64).to(dtype).contiguous()

        kl_raw, kr_raw = kv.split([512, 64], dim=-1)
        ref_kl = torch_npu.npu_rms_norm(kl_raw, w, epsilon=1e-6)[0].view(num_tokens, 1, 512)
        ref_kp = torch_npu.npu_interleave_rope(kr_raw.view(num_tokens, 1, 1, 64), cos, sin).view(num_tokens, 1, 64)

        out = mod.triton_mla_kv_norm_interleave_rope(kv, w, cos, sin, 512, 64, 1e-6)
        assert out is not None
        tri_kl, tri_kp = out
        assert tri_kl.shape == ref_kl.shape and tri_kp.shape == ref_kp.shape
        assert (
            torch.nn.functional.cosine_similarity(tri_kl.float().flatten(), ref_kl.float().flatten(), dim=0).item()
            > 0.99999
        )
        assert torch.equal(tri_kp, ref_kp)

    # 2. Q-A strided slice + RMSNorm + dynamic quant: eager must fall back, force/graph accurate.
    qkv_a = torch.randn((64, 576 + 1536), dtype=torch.bfloat16, device=device) * 0.5
    qw = (torch.randn(1536, dtype=torch.bfloat16, device=device) * 0.25 + 1.0).contiguous()
    assert mod.triton_mla_qa_rmsnorm_dynamic_quant(qkv_a, qw, 576, 1536, 1e-6) is None

    _, q_a = qkv_a.split([576, 1536], dim=-1)
    ref_qc = torch_npu.npu_rms_norm(q_a, qw, epsilon=1e-6)[0]
    ref_i8, ref_s = torch_npu.npu_dynamic_quant(ref_qc)
    out_qa = mod.triton_mla_qa_rmsnorm_dynamic_quant(qkv_a, qw, 576, 1536, 1e-6, force_enable=True)
    assert out_qa is not None
    tri_qc, tri_i8, tri_s = out_qa
    assert (
        torch.nn.functional.cosine_similarity(tri_qc.float().flatten(), ref_qc.float().flatten(), dim=0).item()
        > 0.99999
    )
    assert (
        torch.nn.functional.cosine_similarity(
            (tri_i8.float() * tri_s[:, None]).flatten(),
            (ref_i8.float() * ref_s[:, None]).flatten(),
            dim=0,
        ).item()
        > 0.99999
    )

    # 3. Real NPUGraph capture/replay verifying both kernels execute inside graph.
    kv_g = torch.randn((64, 576), dtype=torch.bfloat16, device=device) * 0.5
    w_g = (torch.randn(512, dtype=torch.bfloat16, device=device) * 0.25 + 1.0).contiguous()
    ang_g = torch.randn((64, 32), dtype=torch.float32, device=device)
    cos_g = torch.cat([ang_g.cos(), ang_g.cos()], dim=-1).view(64, 1, 1, 64).to(torch.bfloat16).contiguous()
    sin_g = torch.cat([ang_g.sin(), ang_g.sin()], dim=-1).view(64, 1, 1, 64).to(torch.bfloat16).contiguous()
    ref_kp_g = torch_npu.npu_interleave_rope(kv_g[:, 512:].view(64, 1, 1, 64), cos_g, sin_g).view(64, 1, 64)

    _ = mod.triton_mla_kv_norm_interleave_rope(kv_g, w_g, cos_g, sin_g, 512, 64, 1e-6)
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        g_kv = mod.triton_mla_kv_norm_interleave_rope(kv_g, w_g, cos_g, sin_g, 512, 64, 1e-6)
        g_qa = mod.triton_mla_qa_rmsnorm_dynamic_quant(qkv_a, qw, 576, 1536, 1e-6)
    assert g_kv is not None and g_qa is not None
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(g_kv[1], ref_kp_g)
    assert (
        torch.nn.functional.cosine_similarity(g_qa[0].float().flatten(), ref_qc.float().flatten(), dim=0).item()
        > 0.99999
    )
    del g
