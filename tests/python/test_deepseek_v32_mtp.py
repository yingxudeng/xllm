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

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from xllm.python.models import deepseek_v32_mtp


@pytest.fixture
def draft() -> deepseek_v32_mtp.DeepseekV32MtpForCausalLM:
    pytest.importorskip("torch_npu")
    return deepseek_v32_mtp.DeepseekV32MtpForCausalLM(
        {
            "hidden_size": 4,
            "n_heads": 1,
            "n_layers": 1,
            "vocab_size": 16,
            "intermediate_size": 8,
            "q_lora_rank": 4,
            "kv_lora_rank": 2,
            "qk_nope_head_dim": 2,
            "qk_rope_head_dim": 4,
            "v_head_dim": 2,
            "index_topk": 0,
            "max_position_embeddings": 8,
            "original_max_position_embeddings": 8,
            "dtype": torch.float32,
        },
        {},
        torch.device("cpu"),
    )


def _mtp_input_stub(enable_rot: bool) -> SimpleNamespace:
    hidden_size = 8
    enorm = nn.RMSNorm(hidden_size, eps=1e-6)
    hnorm = nn.RMSNorm(hidden_size, eps=1e-6)
    with torch.no_grad():
        enorm.weight.copy_(torch.linspace(0.5, 1.5, hidden_size))
        hnorm.weight.copy_(torch.linspace(1.5, 0.5, hidden_size))
    return SimpleNamespace(
        embed_tokens=nn.Embedding(16, hidden_size),
        rot=nn.Linear(hidden_size, hidden_size, bias=False),
        enorm=enorm,
        hnorm=hnorm,
        eh_proj=nn.Identity(),
        _cp_context=lambda: None,
        _prepare_token_hidden=lambda hidden, positions: hidden,
        _prepare_layer_inputs=lambda hidden, positions, cp_context: (hidden, None, None),
        _recurrent_hidden=lambda hidden, residual: hidden,
        _format_mtp_output=lambda hidden, topk: hidden,
        layers=(),
        enable_rot=enable_rot,
    )


def _cpu_fused_eh_reference(
    embed: torch.Tensor,
    carried: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.cat(
        (
            nn.functional.rms_norm(embed, (embed.shape[-1],), enorm_weight, eps),
            nn.functional.rms_norm(carried, (carried.shape[-1],), hnorm_weight, eps),
        ),
        dim=-1,
    )


def test_mtp_constructor_defers_shared_target_modules(draft: deepseek_v32_mtp.DeepseekV32MtpForCausalLM) -> None:
    assert draft.lm_head is None
    assert draft.model.embed_tokens is None


def test_mtp_load_rejects_missing_required_weights(draft: deepseek_v32_mtp.DeepseekV32MtpForCausalLM) -> None:
    with (
        patch.object(draft, "load_decoder_weights"),
        pytest.raises(KeyError, match=r"eh_proj\.weight"),
    ):
        draft.load_weights([])


@pytest.mark.parametrize("enable_rot", [False, True])
@pytest.mark.parametrize("with_carried", [False, True])
def test_mtp_cpu_eh_input_matches_reference(
    enable_rot: bool,
    with_carried: bool,
) -> None:
    torch.manual_seed(2026)
    model = _mtp_input_stub(enable_rot)
    input_ids = torch.tensor([1, 2])
    positions = torch.tensor([0, 1])
    carried = torch.randn(2, 8) if with_carried else None
    token_hidden = model.embed_tokens(input_ids)
    input_embedding = token_hidden if carried is None else carried
    rotated_embedding = model.rot(input_embedding) if enable_rot else input_embedding
    expected = _cpu_fused_eh_reference(
        token_hidden,
        rotated_embedding,
        model.enorm.weight,
        model.hnorm.weight,
        model.enorm.eps,
    )

    result = deepseek_v32_mtp.DeepseekV32MtpModel.forward(model, input_ids, positions, carried)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


@pytest.mark.parametrize("shape", [(1, 7168), (8, 128), (2, 3, 128)])
def test_npu_fused_eh_norm_matches_legacy_bf16(shape: tuple[int, ...]) -> None:
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from xllm.python.kernels_npu.triton.eh_norm import fused_eh_norm

    torch.manual_seed(2026)
    eps = 1e-6
    embed = torch.randn(shape, dtype=torch.float32).to(device="npu", dtype=torch.bfloat16)
    carried = torch.randn(shape, dtype=torch.float32).to(device="npu", dtype=torch.bfloat16)
    enorm_weight = torch.randn(shape[-1], dtype=torch.float32).to(device="npu", dtype=torch.bfloat16)
    hnorm_weight = torch.randn(shape[-1], dtype=torch.float32).to(device="npu", dtype=torch.bfloat16)

    old_embed, _ = torch_npu.npu_rms_norm(embed, enorm_weight, eps)
    old_carried, _ = torch_npu.npu_rms_norm(carried, hnorm_weight, eps)
    legacy = torch.cat((old_embed, old_carried), dim=-1)
    fused = fused_eh_norm(embed, carried, enorm_weight, hnorm_weight, eps)
    torch.npu.synchronize()

    assert fused.shape == legacy.shape
    assert fused.dtype == legacy.dtype == torch.bfloat16
    torch.testing.assert_close(fused.cpu(), legacy.cpu(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("shape", [(0, 128), (2, 0, 128)])
def test_npu_fused_eh_norm_handles_empty_inputs(shape: tuple[int, ...]) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from xllm.python.kernels_npu.triton.eh_norm import fused_eh_norm

    embed = torch.empty(shape, dtype=torch.bfloat16, device="npu")
    carried = torch.empty(shape, dtype=torch.bfloat16, device="npu")
    enorm_weight = torch.ones(shape[-1], dtype=torch.bfloat16, device="npu")
    hnorm_weight = torch.ones(shape[-1], dtype=torch.bfloat16, device="npu")

    fused = fused_eh_norm(embed, carried, enorm_weight, hnorm_weight, 1e-6)
    torch.npu.synchronize()

    assert fused.shape == (*shape[:-1], 2 * shape[-1])
    assert fused.dtype == torch.bfloat16
    assert fused.device == embed.device


@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("num_heads", [1, 64])
@pytest.mark.parametrize("num_tokens", [0, 1, 16])
def test_npu_rope_siso_matches_reference(
    is_neox_style: bool,
    num_heads: int,
    num_tokens: int,
) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from xllm.python.kernels_npu.triton.rope_siso import rope_forward_triton_siso

    torch.manual_seed(2026)
    rope_dim = 64
    head_dim = 128
    x = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.float32).to(device="npu", dtype=torch.bfloat16)
    angles = torch.randn(num_tokens, rope_dim // 2, dtype=torch.float32, device="npu")
    cos = angles.cos().to(torch.bfloat16)
    sin = angles.sin().to(torch.bfloat16)

    x_pe = x[..., :rope_dim].float()
    x_nope = x[..., rope_dim:]
    c = cos.unsqueeze(1).float()
    s = sin.unsqueeze(1).float()
    if is_neox_style:
        half = rope_dim // 2
        x1, x2 = x_pe[..., :half], x_pe[..., half:]
        ref_pe = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
    else:
        x1, x2 = x_pe[..., 0::2], x_pe[..., 1::2]
        ref_pe = torch.stack((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).flatten(-2)
    ref = torch.cat((ref_pe.to(torch.bfloat16), x_nope), dim=-1)

    out = x.clone()
    ret = rope_forward_triton_siso(out, cos, sin, rope_dim=rope_dim, is_neox_style=is_neox_style)
    torch.npu.synchronize()

    assert ret is out
    if num_tokens > 0:
        torch.testing.assert_close(out.cpu(), ref.cpu(), atol=6.5e-2, rtol=2e-2)
