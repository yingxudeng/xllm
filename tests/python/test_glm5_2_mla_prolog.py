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

"""Unit and Ascend NPU parity tests for GLM-5.2/5.3 fused mla_prolog_v3 decode."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from xllm.python.attention.backend import MlaPreprocessContext
from xllm.python.models import deepseek_v32, glm5_2
from xllm.python.models.glm5_2 import Glm52Config, Glm52MLAAttention


def _make_cfg(
    *,
    hidden_size: int = 64,
    q_lora_rank: int = 32,
    kv_lora_rank: int = 512,
    qk_nope_head_dim: int = 128,
    qk_rope_head_dim: int = 64,
    v_head_dim: int = 128,
    num_heads: int = 2,
    index_n_heads: int = 2,
    index_head_dim: int = 64,
    shared: bool = False,
) -> Glm52Config:
    return Glm52Config.from_dict(
        {
            "model_type": "glm_moe_dsa",
            "hidden_size": hidden_size,
            "num_hidden_layers": 1,
            "vocab_size": 256,
            "num_attention_heads": num_heads,
            "kv_lora_rank": kv_lora_rank,
            "q_lora_rank": q_lora_rank,
            "qk_nope_head_dim": qk_nope_head_dim,
            "qk_rope_head_dim": qk_rope_head_dim,
            "v_head_dim": v_head_dim,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1e6,
            "max_position_embeddings": 4096,
            "index_n_heads": index_n_heads,
            "index_head_dim": index_head_dim,
            "index_topk": 64,
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "intermediate_size": 64,
            "routed_scaling_factor": 1.0,
            "n_group": 1,
            "topk_group": 1,
            "indexer_types": ["shared"] if shared else ["full"],
            "torch_dtype": "bfloat16",
        },
        {},
    )


def _set_dynamic_flags(attn: Glm52MLAAttention, dynamic: bool = True) -> None:
    attn.q_a_proj._set_dynamic_activation(dynamic)
    attn.kv_a_proj_with_mqa._set_dynamic_activation(dynamic)
    attn.q_b_proj._set_dynamic_activation(dynamic)
    attn.o_proj._set_dynamic_activation(dynamic)
    if attn.indexer is not None:
        attn.indexer.wq_b._set_dynamic_activation(dynamic)


def test_prolog_gate_env_and_dispatch_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_cfg()
    attn = Glm52MLAAttention(cfg, layer_id=0, device=torch.device("cpu"))
    _set_dynamic_flags(attn, dynamic=True)
    attn._use_fused_mla_decode = True
    attn._fused_mla_ready = True
    attn._dynamic_mla_ready = True
    attn._combined_qkv = attn.q_a_proj

    kv_cache = torch.zeros(1, 16, 1, 512, dtype=torch.bfloat16)
    rope_cache = torch.zeros(1, 16, 1, 64, dtype=torch.bfloat16)
    slots = torch.tensor([1, 2], dtype=torch.int32)
    slots_i64 = slots.to(torch.int64)
    ctx = MlaPreprocessContext(kv_cache=kv_cache, rope_cache=rope_cache, slot_mapping=slots)

    hidden = torch.randn(2, 64, dtype=torch.bfloat16)
    cos = torch.ones(2, 1, 1, 64, dtype=torch.bfloat16)
    sin = torch.zeros(2, 1, 1, 64, dtype=torch.bfloat16)

    calls: list[tuple[str, dict[str, object]]] = []

    def fake_supports(*args: object) -> bool:
        return True

    def fake_prolog(
        hidden_in: torch.Tensor,
        w_dq: torch.Tensor,
        s_dq: torch.Tensor,
        w_uq: torch.Tensor,
        s_uq: torch.Tensor,
        w_uk: torch.Tensor,
        w_dkv: torch.Tensor,
        s_dkv: torch.Tensor,
        q_norm: torch.Tensor,
        kv_norm: torch.Tensor,
        r_cos: torch.Tensor,
        r_sin: torch.Tensor,
        slot_in: torch.Tensor,
        kvc: torch.Tensor,
        rc: torch.Tensor,
        q_eps: float,
        kv_eps: float,
        hidden_scale: torch.Tensor | None = None,
        slot_mapping_int64: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        calls.append(
            (
                "prolog",
                {
                    "hidden_scale": hidden_scale,
                    "slot_mapping_int64": slot_mapping_int64,
                    "w_dq_is_q_a": w_dq is attn.q_a_proj.weight,
                    "w_dkv_is_kv_a": w_dkv is attn.kv_a_proj_with_mqa.weight,
                },
            )
        )
        return (
            torch.zeros(2, 32, dtype=torch.int8),
            torch.ones(2, dtype=torch.float32),
            torch.zeros(2, 2, 512, dtype=torch.bfloat16),
            torch.zeros(2, 2, 64, dtype=torch.bfloat16),
        )

    def fake_dynamic(*args: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        calls.append(("dynamic", {}))
        return (
            torch.zeros(2, 32, dtype=torch.int8),
            torch.ones(2, dtype=torch.float32),
            torch.zeros(2, 2, 512, dtype=torch.bfloat16),
            torch.zeros(2, 2, 64, dtype=torch.bfloat16),
        )

    fake_kernels = SimpleNamespace(
        supports_mla_prolog_v3=fake_supports,
        deepseek_mla_preprocess_decode_prolog=fake_prolog,
        deepseek_mla_preprocess_decode_dynamic=fake_dynamic,
    )
    monkeypatch.setattr(glm5_2, "kernels", fake_kernels)
    monkeypatch.setattr(deepseek_v32, "kernels", fake_kernels)

    # 1. Enabled path routes to mla_prolog_v3 and forwards slot_mapping_int64 + hidden_scale.
    monkeypatch.delenv("XLLM_ENABLE_MLA_PROLOG", raising=False)
    monkeypatch.delenv("G53_MLA_PROLOG", raising=False)
    q_c, q_lat, q_pe = attn._preprocess_decode(hidden, cos, sin, ctx, hidden_scale=None, slot_mapping_int64=slots_i64)
    assert isinstance(q_c, tuple) and q_c[1].shape == (2,)
    assert q_lat.shape == (2, 2, 512) and q_pe.shape == (2, 2, 64)
    assert calls[-1][0] == "prolog"
    assert calls[-1][1]["slot_mapping_int64"] is not None
    assert calls[-1][1]["w_dq_is_q_a"] is True
    assert calls[-1][1]["w_dkv_is_kv_a"] is True

    # 2. XLLM_ENABLE_MLA_PROLOG=0 cleanly falls back to deepseek_mla_preprocess_decode_dynamic.
    monkeypatch.setenv("XLLM_ENABLE_MLA_PROLOG", "0")
    attn._preprocess_decode(hidden, cos, sin, ctx)
    assert calls[-1][0] == "dynamic"

    # 3. G53_MLA_PROLOG=0 also falls back.
    monkeypatch.delenv("XLLM_ENABLE_MLA_PROLOG", raising=False)
    monkeypatch.setenv("G53_MLA_PROLOG", "0")
    attn._preprocess_decode(hidden, cos, sin, ctx)
    assert calls[-1][0] == "dynamic"

    # 4. Non-dynamic indexer wq_b declines prolog.
    monkeypatch.delenv("G53_MLA_PROLOG", raising=False)
    assert attn.indexer is not None
    attn.indexer.wq_b._set_dynamic_activation(False)
    assert attn._can_use_mla_prolog(ctx) is False


def test_supports_mla_prolog_v3_layout_and_dtype_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        from xllm.python.kernels_npu import mla as npu_mla
    except Exception:
        pytest.skip("kernels_npu requires torch_npu")

    bf16_kv = torch.zeros(1, 16, 1, 512, dtype=torch.bfloat16)
    bf16_kr = torch.zeros(1, 16, 1, 64, dtype=torch.bfloat16)
    fp16_kv = torch.zeros(1, 16, 1, 512, dtype=torch.float16)
    w = torch.zeros(16, 16, dtype=torch.int8)

    monkeypatch.setattr(npu_mla, "is_mla_prolog_v3_ready", lambda: False)
    assert npu_mla.supports_mla_prolog_v3(bf16_kv, bf16_kr, w, w, w, 512, 128, 64) is False

    monkeypatch.setattr(npu_mla, "is_mla_prolog_v3_ready", lambda: True)
    nz_fmt = npu_mla.torch_npu.Format.FRACTAL_NZ
    nd_fmt = npu_mla.torch_npu.Format.ND

    monkeypatch.setattr(npu_mla, "_mla_cache_mode", lambda t: "PA")
    monkeypatch.setattr(npu_mla.torch_npu, "get_npu_format", lambda t: nz_fmt)
    assert npu_mla.supports_mla_prolog_v3(bf16_kv, bf16_kr, w, w, w, 512, 128, 64) is True

    assert npu_mla.supports_mla_prolog_v3(bf16_kv, bf16_kr, w, w, w, 256, 128, 64) is False
    assert npu_mla.supports_mla_prolog_v3(fp16_kv, bf16_kr, w, w, w, 512, 128, 64) is False

    monkeypatch.setattr(npu_mla, "_mla_cache_mode", lambda t: "PA_NZ")
    assert npu_mla.supports_mla_prolog_v3(bf16_kv, bf16_kr, w, w, w, 512, 128, 64) is False

    monkeypatch.setattr(npu_mla, "_mla_cache_mode", lambda t: "PA")
    monkeypatch.setattr(npu_mla.torch_npu, "get_npu_format", lambda t: nd_fmt)
    assert npu_mla.supports_mla_prolog_v3(bf16_kv, bf16_kr, w, w, w, 512, 128, 64) is False


@pytest.mark.skipif(os.environ.get("XLLM_TEST_NPU") != "1", reason="Requires Ascend NPU with cann_ops_transformer")
def test_glm5_2_mla_prolog_npu_parity_and_aclgraph(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch_npu
    import xllm_kernel
    from xllm_kernel.ops.attention.mla import has_mla_prolog_v3, is_mla_prolog_v3_ready

    if not has_mla_prolog_v3():
        pytest.skip("cann_ops_transformer.mla_prolog not available in this CANN image")

    torch_npu.npu.config.allow_internal_format = True
    if not is_mla_prolog_v3_ready():
        xllm_kernel.initialize(device="npu", operations=("mla_prolog_v3",))

    from xllm.python import kernels_npu

    # Bind pure-torch_npu fallbacks for any uninitialized ATB-backed ops when running
    # outside a full C++ xllm-kernel build.
    def _quant_matmul(x1, x2, _tx2, scale, _offset, pertoken, bias, out_dtype):
        return torch_npu.npu_quant_matmul(x1, x2, scale, pertoken_scale=pertoken, bias=bias, output_dtype=out_dtype)

    monkeypatch.setattr(
        kernels_npu, "prepare_quant_weight", lambda w: torch_npu.npu_format_cast(w.transpose(0, 1).contiguous(), 29)
    )
    monkeypatch.setattr(kernels_npu, "dynamic_quant", lambda x: torch_npu.npu_dynamic_quant(x))
    monkeypatch.setattr(kernels_npu, "quant_matmul", _quant_matmul)
    monkeypatch.setattr(kernels_npu.mla, "dynamic_quant", lambda x: torch_npu.npu_dynamic_quant(x))
    monkeypatch.setattr(kernels_npu.mla, "quant_matmul", _quant_matmul)
    monkeypatch.setattr(
        kernels_npu.mla,
        "matmul_ein_sum",
        lambda x, w: torch_npu.npu_transpose_batchmatmul(x, w, perm_x1=[1, 0, 2], perm_x2=[0, 1, 2], perm_y=[1, 0, 2]),
    )
    monkeypatch.setattr(kernels_npu.mla, "rms_norm", lambda x, w, eps: torch_npu.npu_rms_norm(x, w, eps)[0])
    monkeypatch.setattr(
        kernels_npu.mla,
        "rms_norm_dynamic_quant",
        lambda x, w, eps: torch_npu.npu_dynamic_quant(torch_npu.npu_rms_norm(x, w, eps)[0]),
    )
    monkeypatch.setattr(glm5_2, "kernels", kernels_npu)
    monkeypatch.setattr(deepseek_v32, "kernels", kernels_npu)

    dev = torch.device("npu:0")
    torch.manual_seed(7)
    cfg = _make_cfg(
        hidden_size=6144,
        q_lora_rank=2048,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        num_heads=32,
        index_n_heads=32,
        index_head_dim=128,
        shared=False,
    )
    attn = Glm52MLAAttention(cfg, layer_id=0, device=dev)
    _set_dynamic_flags(attn, dynamic=True)
    assert attn.indexer is not None
    with torch.no_grad():
        for lin in (attn.q_a_proj, attn.kv_a_proj_with_mqa, attn.q_b_proj, attn.o_proj, attn.indexer.wq_b):
            lin.weight.random_(-6, 6)
            lin.weight_scale.uniform_(0.002, 0.01)
            lin.weight_offset.zero_()
        attn.kv_b_proj.weight.normal_(0.0, 0.02)
        attn.q_a_layernorm.weight.uniform_(0.8, 1.2)
        attn.kv_a_layernorm.weight.uniform_(0.8, 1.2)
    attn.process_weights_after_loading()
    attn._use_fused_mla_decode = True

    B = 8
    hidden = (torch.randn(B, 6144, dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
    theta = torch.randn(B, 32, dtype=torch.float32, device=dev)
    c_half, s_half = torch.cos(theta).to(torch.bfloat16), torch.sin(theta).to(torch.bfloat16)
    rope_cos = torch.stack([c_half, c_half], dim=-1).reshape(B, 1, 1, 64).contiguous()
    rope_sin = torch.stack([s_half, s_half], dim=-1).reshape(B, 1, 1, 64).contiguous()
    # Include unowned DCP -1 slots alongside valid paged slots.
    slots = torch.tensor([-1, 3, 5, -1, 17, 129, 255, 12], dtype=torch.int32, device=dev)
    slots_i64 = slots.to(torch.int64)

    kv_split = torch.ones(4, 128, 1, 512, dtype=torch.bfloat16, device=dev)
    kr_split = torch.ones(4, 128, 1, 64, dtype=torch.bfloat16, device=dev)
    kv_pro = kv_split.clone()
    kr_pro = kr_split.clone()

    ctx_split = MlaPreprocessContext(kv_cache=kv_split, rope_cache=kr_split, slot_mapping=slots)
    ctx_pro = MlaPreprocessContext(kv_cache=kv_pro, rope_cache=kr_pro, slot_mapping=slots)

    for prequant in (False, True):
        kv_split.fill_(1.0)
        kr_split.fill_(1.0)
        kv_pro.fill_(1.0)
        kr_pro.fill_(1.0)
        if prequant:
            h_in, h_scale = kernels_npu.dynamic_quant(hidden)
        else:
            h_in, h_scale = hidden, None

        monkeypatch.setenv("XLLM_ENABLE_MLA_PROLOG", "0")
        qc_s, ql_s, qp_s = attn._preprocess_decode(h_in, rope_cos, rope_sin, ctx_split, h_scale, slots_i64)
        monkeypatch.delenv("XLLM_ENABLE_MLA_PROLOG", raising=False)
        assert attn._can_use_mla_prolog(ctx_pro) is True
        qc_p, ql_p, qp_p = attn._preprocess_decode(h_in, rope_cos, rope_sin, ctx_pro, h_scale, slots_i64)
        torch.npu.synchronize()

        assert isinstance(qc_p, tuple) and qc_p[1].shape == (B,)
        # Verify downstream indexer W8A8 projection consumes prolog (q_c, q_c_scale) directly.
        idx_q_s = attn.indexer.wq_b.forward_quantized(*qc_s)
        idx_q_p = attn.indexer.wq_b.forward_quantized(*qc_p)
        torch.npu.synchronize()

        for a, b in ((ql_s, ql_p), (qp_s, qp_p), (kv_split, kv_pro), (kr_split, kr_pro), (idx_q_s, idx_q_p)):
            cos_sim = torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
            assert cos_sim > 0.9998, f"parity mismatch (prequant={prequant}): cos={cos_sim}"
        assert torch.equal(kv_pro[0, 0], torch.ones_like(kv_pro[0, 0]))

    # Verify ACLGraph capture and replay.
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        g_qc, g_ql, g_qp = attn._preprocess_decode(hidden, rope_cos, rope_sin, ctx_pro, None, slots_i64)
        g_idx = attn.indexer.wq_b.forward_quantized(*g_qc)
    g.replay()
    torch.npu.synchronize()
    assert g_ql.shape == (B, 32, 512) and g_qp.shape == (B, 32, 64) and g_idx.shape == (B, 32 * 128)
