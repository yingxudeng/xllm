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
import sys
import types
from pathlib import Path

import pytest
import torch


def _load_triton_module():
    path = Path(__file__).resolve().parents[2] / "xllm/python/kernels_npu/triton/qwen3_mrope_qknorm.py"
    spec = importlib.util.spec_from_file_location("qwen3_mrope_qknorm_standalone", path)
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


def _ref_qkv_qknorm_mrope_npu(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    mrope_section: list[int],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_eps: float,
    k_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch_npu

    num_tokens = qkv.size(0)
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    q = torch_npu.npu_rms_norm(
        qkv[:, :q_size].reshape(num_tokens * num_heads, head_dim),
        q_weight,
        epsilon=q_eps,
    )[0].view(num_tokens, q_size)
    k = torch_npu.npu_rms_norm(
        qkv[:, q_size : q_size + kv_size].reshape(num_tokens * num_kv_heads, head_dim),
        k_weight,
        epsilon=k_eps,
    )[0].view(num_tokens, kv_size)
    v = qkv[:, q_size + kv_size :].contiguous()
    q, k = torch_npu.npu_mrope(
        positions.to(torch.int64),
        q,
        k,
        cos_sin_cache,
        head_dim,
        mrope_section=list(mrope_section),
        rotary_mode="half",
        cache_mode="interleave",
    )
    return q, k, v


def _ref_qkv_qknorm_mrope_math(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    mrope_section: list[int],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_eps: float,
    k_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens = qkv.size(0)
    half_d = head_dim // 2
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim

    q_raw = qkv[:, :q_size].reshape(num_tokens, num_heads, head_dim).float()
    k_raw = qkv[:, q_size : q_size + kv_size].reshape(num_tokens, num_kv_heads, head_dim).float()
    v = qkv[:, q_size + kv_size :].contiguous()

    q_norm = q_raw * torch.rsqrt(q_raw.pow(2).mean(dim=-1, keepdim=True) + q_eps) * q_weight.float()
    k_norm = k_raw * torch.rsqrt(k_raw.pow(2).mean(dim=-1, keepdim=True) + k_eps) * k_weight.float()

    pos64 = positions.to(torch.int64)
    cos_full = cos_sin_cache[:, :half_d].float()
    sin_full = cos_sin_cache[:, half_d:].float()
    cos = cos_full[pos64[0]].clone()
    sin = sin_full[pos64[0]].clone()
    for axis, offset in ((1, 1), (2, 2)):
        end = min(mrope_section[axis] * 3, half_d)
        idx = slice(offset, end, 3)
        cos[:, idx] = cos_full[pos64[axis]][:, idx]
        sin[:, idx] = sin_full[pos64[axis]][:, idx]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    q1, q2 = q_norm[..., :half_d], q_norm[..., half_d:]
    k1, k2 = k_norm[..., :half_d], k_norm[..., half_d:]
    q_rot = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1).to(qkv.dtype).reshape(num_tokens, q_size)
    k_rot = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1).to(qkv.dtype).reshape(num_tokens, kv_size)
    return q_rot, k_rot, v


def test_triton_qwen3_qkv_qknorm_mrope_cpu_and_guard_fallback() -> None:
    mod = _load_triton_module()
    qkv = torch.randn(4, (4 + 2 * 2) * 64, dtype=torch.bfloat16)
    qw = torch.ones(64, dtype=torch.bfloat16)
    kw = torch.ones(64, dtype=torch.bfloat16)
    positions = torch.zeros((3, 4), dtype=torch.int64)
    cache = torch.ones((16, 64), dtype=torch.bfloat16)
    assert mod.triton_qwen3_qkv_qknorm_mrope(qkv, qw, kw, positions, cache, [12, 10, 10], 4, 2, 64, 1e-6) is None
    assert mod.triton_qwen3_qkv_qknorm_mrope(qkv, qw, kw, positions[0], cache, [12, 10, 10], 4, 2, 64, 1e-6) is None
    assert mod.triton_qwen3_qkv_qknorm_mrope(qkv, qw, kw, positions, cache, [10, 10, 10], 4, 2, 64, 1e-6) is None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_triton_qwen3_qkv_qknorm_mrope_npu_accuracy_and_graph() -> None:
    mod = _load_triton_module()
    device = torch.device("npu")

    # Configs supported by torch_npu.npu_mrope (verified directly against CANN aclnn).
    npu_mrope_configs = [
        (1, 32, 8, 128, [24, 20, 20], torch.bfloat16, torch.int64),
        (17, 16, 4, 128, [24, 20, 20], torch.bfloat16, torch.int32),
        (65, 12, 4, 128, [24, 20, 20], torch.bfloat16, torch.int64),
        (48, 16, 4, 128, [24, 20, 20], torch.float16, torch.int64),
        (128, 32, 8, 128, [24, 20, 20], torch.bfloat16, torch.int64),
    ]
    # General configs (e.g., D=64 or FP32) verified against exact FP32 interleaved mRoPE math.
    general_configs = [
        (33, 8, 2, 64, [12, 10, 10], torch.float16, torch.int64),
        (19, 16, 4, 128, [24, 20, 20], torch.float32, torch.int64),
    ]
    torch.manual_seed(42)
    for use_aclnn, configs in ((True, npu_mrope_configs), (False, general_configs)):
        for num_tokens, hq, hk, d, section, dtype, pos_dtype in configs:
            max_pos = 512
            qkv = torch.randn((num_tokens, (hq + 2 * hk) * d), dtype=dtype, device=device) * 0.5
            qw = (torch.randn(d, dtype=dtype, device=device) * 0.25 + 1.0).contiguous()
            kw = (torch.randn(d, dtype=dtype, device=device) * 0.25 + 1.0).contiguous()
            positions = torch.randint(0, max_pos, (3, num_tokens), dtype=pos_dtype, device=device)
            angles = torch.randn((max_pos, d // 2), dtype=torch.float32, device=device)
            cache = torch.cat([angles.cos(), angles.sin()], dim=-1).to(dtype).contiguous()

            ref_fn = _ref_qkv_qknorm_mrope_npu if use_aclnn else _ref_qkv_qknorm_mrope_math
            ref_q, ref_k, ref_v = ref_fn(qkv, qw, kw, positions, cache, section, hq, hk, d, 1e-6, 2e-6)
            out = mod.triton_qwen3_qkv_qknorm_mrope(qkv, qw, kw, positions, cache, section, hq, hk, d, 1e-6, 2e-6)
            assert out is not None
            tri_q, tri_k, tri_v = out
            assert tri_q.shape == ref_q.shape and tri_q.is_contiguous()
            assert tri_k.shape == ref_k.shape and tri_k.is_contiguous()
            assert tri_v.shape == ref_v.shape and tri_v.is_contiguous()
            assert torch.equal(tri_v, ref_v)

            cos_q = torch.nn.functional.cosine_similarity(
                tri_q.float().flatten(), ref_q.float().flatten(), dim=0
            ).item()
            cos_k = torch.nn.functional.cosine_similarity(
                tri_k.float().flatten(), ref_k.float().flatten(), dim=0
            ).item()
            min_cos = 0.99999 if dtype != torch.float32 else 0.999999
            assert cos_q >= min_cos, f"cos_q={cos_q} for cfg={(num_tokens, hq, hk, d, section, dtype)}"
            assert cos_k >= min_cos, f"cos_k={cos_k} for cfg={(num_tokens, hq, hk, d, section, dtype)}"
            if dtype == torch.float32:
                torch.testing.assert_close(tri_q, ref_q, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(tri_k, ref_k, atol=1e-5, rtol=1e-5)

    # Guard checks on NPU: zero tokens returns None.
    qkv0 = torch.empty((0, (8 + 4) * 128), dtype=torch.bfloat16, device=device)
    qw = torch.ones(128, dtype=torch.bfloat16, device=device)
    kw = torch.ones(128, dtype=torch.bfloat16, device=device)
    pos0 = torch.empty((3, 0), dtype=torch.int64, device=device)
    cache = torch.ones((32, 128), dtype=torch.bfloat16, device=device)
    assert mod.triton_qwen3_qkv_qknorm_mrope(qkv0, qw, kw, pos0, cache, [24, 20, 20], 8, 2, 128, 1e-6) is None

    # Real NPUGraph capture + replay verification.
    t_graph, hq, hk, d = 64, 32, 8, 128
    qkv_g = torch.randn((t_graph, (hq + 2 * hk) * d), dtype=torch.bfloat16, device=device) * 0.5
    pos_g = torch.randint(0, 32, (3, t_graph), dtype=torch.int64, device=device)
    ref_q_g, ref_k_g, ref_v_g = _ref_qkv_qknorm_mrope_npu(
        qkv_g, qw, kw, pos_g, cache, [24, 20, 20], hq, hk, d, 1e-6, 1e-6
    )
    _ = mod.triton_qwen3_qkv_qknorm_mrope(qkv_g, qw, kw, pos_g, cache, [24, 20, 20], hq, hk, d, 1e-6)
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        gq, gk, gv = mod.triton_qwen3_qkv_qknorm_mrope(qkv_g, qw, kw, pos_g, cache, [24, 20, 20], hq, hk, d, 1e-6)
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(gv, ref_v_g)
    assert (
        torch.nn.functional.cosine_similarity(gq.float().flatten(), ref_q_g.float().flatten(), dim=0).item() > 0.99999
    )
    assert (
        torch.nn.functional.cosine_similarity(gk.float().flatten(), ref_k_g.float().flatten(), dim=0).item() > 0.99999
    )
    del g


def test_qwen3_attention_mrope_wires_triton_helper_with_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Qwen3Attention dispatches to fused mRoPE helper and falls back cleanly."""
    qwen3_path = Path(__file__).resolve().parents[2] / "xllm/python/models/qwen3.py"
    fake_pkg = types.ModuleType("xllm.python")
    fake_kernels = types.SimpleNamespace(
        mrope=lambda *a, **kw: ("fallback_q", "fallback_k"),
        fused_qk_norm_rope=lambda *a, **kw: ("std_q", "std_k", "std_v"),
    )
    fake_layers = types.SimpleNamespace(
        Attention=object,
        ColumnParallelLinear=object,
        GatedMLP=object,
        HiddenParallelEmbedding=object,
        RMSNorm=object,
        RotaryEmbedding=object,
        RowParallelLinear=object,
    )
    fake_cp = types.SimpleNamespace(
        cp_merge_rows=lambda *a, **kw: None,
        cp_shard_positions=lambda *a, **kw: None,
        cp_shard_rows=lambda *a, **kw: None,
    )
    fake_ctx = types.SimpleNamespace(
        get_forward_context=lambda: None,
        record_layer_event=lambda *a, **kw: None,
    )
    fake_ml = types.SimpleNamespace(
        ParallelLoadContext=object,
        ScopedWeightLoader=object,
        StateDictLike=object,
        gqa_head_split=lambda *a, **kw: None,
        load_causal_lm_weights=lambda *a, **kw: None,
        load_gqa_fused_attention=lambda *a, **kw: None,
    )
    fake_aux = types.SimpleNamespace(AuxHiddenCapture=object)
    fake_base = types.SimpleNamespace(PyModelBase=torch.nn.Module, pick_config_value=lambda *a, **kw: None)
    fake_norm = types.SimpleNamespace(rms_norm=lambda x, w, eps: x)
    fake_ops = types.ModuleType("xllm_kernel.ops")
    fake_ops.normalization = fake_norm
    fake_xk = types.ModuleType("xllm_kernel")
    fake_xk.ops = fake_ops
    saved = {}
    stubs = {
        "xllm_kernel": fake_xk,
        "xllm_kernel.ops": fake_ops,
        "xllm_kernel.ops.normalization": fake_norm,
        "xllm": types.ModuleType("xllm"),
        "xllm.python": fake_pkg,
        "xllm.python.kernels": fake_kernels,
        "xllm.python.layers": fake_layers,
        "xllm.python.model_executor": types.ModuleType("xllm.python.model_executor"),
        "xllm.python.model_executor.cp_utils": fake_cp,
        "xllm.python.model_executor.forward_context": fake_ctx,
        "xllm.python.model_loader": fake_ml,
        "xllm.python.models": types.ModuleType("xllm.python.models"),
        "xllm.python.models.aux_hidden_capture": fake_aux,
        "xllm.python.models.base": fake_base,
    }
    fake_pkg.kernels = fake_kernels
    try:
        for k, v in stubs.items():
            saved[k] = sys.modules.get(k)
            sys.modules[k] = v
        spec = importlib.util.spec_from_file_location("qwen3_wired_test", qwen3_path)
        assert spec is not None and spec.loader is not None
        qwen3_mod = importlib.util.module_from_spec(spec)
        saved["qwen3_wired_test"] = sys.modules.get("qwen3_wired_test")
        sys.modules["qwen3_wired_test"] = qwen3_mod
        spec.loader.exec_module(qwen3_mod)

        seen: list[tuple] = []
        attn = qwen3_mod.Qwen3Attention.__new__(qwen3_mod.Qwen3Attention)
        attn.num_heads = 4
        attn.num_kv_heads = 2
        attn.head_dim = 64
        attn.q_size = 256
        attn.kv_size = 128
        attn.q_norm = types.SimpleNamespace(weight=torch.ones(64), eps=1e-6)
        attn.k_norm = types.SimpleNamespace(weight=torch.ones(64), eps=1e-6)
        attn.qkv_proj = lambda h: torch.zeros((2, 512))
        attn.attn = lambda q, k, v: (seen.append((q, k, v)) or "attn_out")
        attn.o_proj = lambda x: f"o:{x}"

        monkeypatch.setattr(
            qwen3_mod,
            "_load_triton_qwen3_qkv_qknorm_mrope",
            lambda: (lambda *a, **kw: ("tri_q", "tri_k", "tri_v")),
        )
        out = attn.forward(
            torch.zeros((3, 2), dtype=torch.int64),
            torch.zeros((2, 16)),
            torch.ones((8, 64)),
            None,
            None,
            [12, 10, 10],
        )
        assert out == "o:attn_out"
        assert seen[-1] == ("tri_q", "tri_k", "tri_v")

        monkeypatch.setattr(qwen3_mod, "_load_triton_qwen3_qkv_qknorm_mrope", lambda: (lambda *a, **kw: None))
        out2 = attn.forward(
            torch.zeros((3, 2), dtype=torch.int64),
            torch.zeros((2, 16)),
            torch.ones((8, 64)),
            None,
            None,
            [12, 10, 10],
        )
        assert out2 == "o:attn_out"
        assert seen[-1][0] == "fallback_q" and seen[-1][1] == "fallback_k"
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev
