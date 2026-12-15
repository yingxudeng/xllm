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
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    return bool(hasattr(torch, "npu") and torch.npu.is_available())


def _load_kernel_module():
    spec = importlib.util.spec_from_file_location(
        "qwen35_qkv_gemma_mrope_test",
        ROOT / "xllm/python/kernels_npu/triton/qwen35_qkv_gemma_mrope.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qwen35_qkv_gemma_mrope_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def _gemma_norm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * (1.0 + w.float())).to(x.dtype)


def _merge_mrope(values: torch.Tensor, section: tuple[int, ...], interleaved: bool) -> torch.Tensor:
    if interleaved:
        merged = values[0].clone()
        _, height, width = section
        merged[:, 1 : height * 3 : 3] = values[1, :, 1 : height * 3 : 3]
        merged[:, 2 : width * 3 : 3] = values[2, :, 2 : width * 3 : 3]
        return merged
    return torch.cat([part[axis] for axis, part in enumerate(values.split(section, dim=-1))], dim=-1)


def _partial_rope_ref(x: torch.Tensor, cos_half: torch.Tensor, sin_half: torch.Tensor) -> torch.Tensor:
    rot_dim = cos_half.shape[-1] * 2
    x_rot = x[..., :rot_dim].float()
    x1, x2 = x_rot.chunk(2, dim=-1)
    c = cos_half.unsqueeze(1).float()
    s = sin_half.unsqueeze(1).float()
    rotated = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(x.dtype)
    if rot_dim == x.shape[-1]:
        return rotated
    return torch.cat((rotated, x[..., rot_dim:]), dim=-1)


def test_qwen35_qkv_gemma_mrope_returns_none_on_cpu() -> None:
    mod = _load_kernel_module()
    qkv = torch.randn(4, (2 * 4 + 2 * 1) * 256, dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.int32)
    qw = torch.zeros(256, dtype=torch.bfloat16)
    kw = torch.zeros(256, dtype=torch.bfloat16)
    cs = torch.randn(64, 64, dtype=torch.bfloat16)
    assert (
        mod.triton_qwen35_split_qkv_gemma_norm_partial_rope(
            qkv,
            pos,
            qw,
            kw,
            cs,
            num_heads=4,
            num_kv_heads=1,
            head_dim=256,
            rotary_dim=64,
            eps=1e-6,
            attn_output_gate=True,
        )
        is None
    )


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_qwen35_qkv_gemma_mrope_npu_variants_and_graph() -> None:
    mod = _load_kernel_module()
    device = torch.device("npu:0")
    eps = 1e-6

    cases = [
        # (T, HQ, HKV, HD, RD, dtype, has_gate, is_3d, section, interleaved, pos_dtype)
        (8, 4, 1, 256, 64, torch.bfloat16, True, False, (), False, torch.int32),
        (17, 4, 1, 256, 64, torch.bfloat16, True, True, (11, 11, 10), True, torch.int32),
        (12, 8, 2, 256, 64, torch.float16, True, True, (11, 11, 10), False, torch.int64),
        (16, 4, 2, 128, 128, torch.bfloat16, False, True, (24, 20, 20), True, torch.int32),
    ]
    for t, hq, hkv, hd, rd, dtype, has_gate, is_3d, section, interleaved, pos_dtype in cases:
        q_mult = 2 if has_gate else 1
        qkv = torch.randn(t, (q_mult * hq + 2 * hkv) * hd, dtype=dtype, device=device)
        qw = torch.randn(hd, dtype=dtype, device=device)
        kw = torch.randn(hd, dtype=dtype, device=device)
        cs = torch.randn(1024, rd, dtype=dtype, device=device)
        pos = torch.randint(0, 512, (3, t) if is_3d else (t,), dtype=pos_dtype, device=device)

        res = mod.triton_qwen35_split_qkv_gemma_norm_partial_rope(
            qkv,
            pos,
            qw,
            kw,
            cs,
            num_heads=hq,
            num_kv_heads=hkv,
            head_dim=hd,
            rotary_dim=rd,
            eps=eps,
            attn_output_gate=has_gate,
            mrope_section=section,
            mrope_interleaved=interleaved,
        )
        assert res is not None
        oq, og, ok, ov = res

        q_size, kv_size = hq * hd, hkv * hd
        if has_gate:
            q_gate, rk, rv = qkv.split([2 * q_size, kv_size, kv_size], dim=-1)
            rq, rg = q_gate.view(-1, hq, 2 * hd).chunk(2, dim=-1)
            rg = rg.reshape(-1, q_size)
        else:
            rq, rk, rv = qkv.split([q_size, kv_size, kv_size], dim=-1)
            rq = rq.view(-1, hq, hd)
            rg = None
        rk = rk.view(-1, hkv, hd)
        rq = _gemma_norm_ref(rq, qw, eps)
        rk = _gemma_norm_ref(rk, kw, eps)
        cached = cs[pos.to(torch.long)]
        half_r = rd // 2
        c_h, s_h = cached[..., :half_r], cached[..., half_r:]
        if is_3d:
            c_h = _merge_mrope(c_h, section, interleaved)
            s_h = _merge_mrope(s_h, section, interleaved)
        rq = _partial_rope_ref(rq, c_h, s_h).reshape(-1, q_size)
        rk = _partial_rope_ref(rk, c_h, s_h).reshape(-1, kv_size)

        assert torch.equal(ov, rv.contiguous())
        if has_gate:
            assert og is not None and rg is not None and torch.equal(og, rg)
        else:
            assert og is None
        assert torch.cosine_similarity(oq.float().reshape(-1), rq.float().reshape(-1), dim=0) > 0.99999
        assert torch.cosine_similarity(ok.float().reshape(-1), rk.float().reshape(-1), dim=0) > 0.99999

    # Verify NPUGraph capture & replay
    qkv = torch.randn(32, (2 * 4 + 2 * 1) * 256, dtype=torch.bfloat16, device=device)
    qw = torch.randn(256, dtype=torch.bfloat16, device=device)
    kw = torch.randn(256, dtype=torch.bfloat16, device=device)
    cs = torch.randn(1024, 64, dtype=torch.bfloat16, device=device)
    pos = torch.randint(0, 512, (3, 32), dtype=torch.int32, device=device)
    ref = mod.triton_qwen35_split_qkv_gemma_norm_partial_rope(
        qkv,
        pos,
        qw,
        kw,
        cs,
        num_heads=4,
        num_kv_heads=1,
        head_dim=256,
        rotary_dim=64,
        eps=eps,
        attn_output_gate=True,
        mrope_section=(11, 11, 10),
        mrope_interleaved=True,
    )
    assert ref is not None
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        got = mod.triton_qwen35_split_qkv_gemma_norm_partial_rope(
            qkv,
            pos,
            qw,
            kw,
            cs,
            num_heads=4,
            num_kv_heads=1,
            head_dim=256,
            rotary_dim=64,
            eps=eps,
            attn_output_gate=True,
            mrope_section=(11, 11, 10),
            mrope_interleaved=True,
        )
    assert got is not None
    g.replay()
    torch.npu.synchronize()
    for a, b in zip(got, ref, strict=True):
        assert a is not None and b is not None and torch.equal(a, b)
    del g
    torch.npu.empty_cache()
