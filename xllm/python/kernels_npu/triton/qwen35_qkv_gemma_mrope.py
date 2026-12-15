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

"""Fused Ascend Triton QKV(G) split + GemmaRMSNorm + partial 1D/3D mRoPE for Qwen3.5."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_PERSISTENT_PROGS = 48
_MAX_EAGER_HEAD_ROWS = 20480
_AXIS_MAP_CACHE: dict[tuple[torch.device, int, tuple[int, ...], bool], torch.Tensor] = {}


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _is_graph_capturing() -> bool:
    npu = getattr(torch, "npu", None)
    fn = getattr(npu, "is_current_stream_capturing", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _get_axis_map(
    device: torch.device,
    half_rotary_dim: int,
    mrope_section: tuple[int, ...],
    mrope_interleaved: bool,
) -> torch.Tensor:
    key = (device, half_rotary_dim, mrope_section, mrope_interleaved)
    cached = _AXIS_MAP_CACHE.get(key)
    if cached is not None:
        return cached
    axis_ids = [0] * half_rotary_dim
    if mrope_interleaved:
        _, height, width = mrope_section
        for idx in range(1, height * 3, 3):
            if idx < half_rotary_dim:
                axis_ids[idx] = 1
        for idx in range(2, width * 3, 3):
            if idx < half_rotary_dim:
                axis_ids[idx] = 2
    else:
        offset = 0
        for axis, size in enumerate(mrope_section):
            for idx in range(offset, min(offset + size, half_rotary_dim)):
                axis_ids[idx] = axis
            offset += size
    with torch.inference_mode(False):
        tensor = torch.tensor(axis_ids, dtype=torch.int32, device=device)
    _AXIS_MAP_CACHE[key] = tensor
    return tensor


@triton.jit
def _qwen35_qkv_gemma_partial_rope_kernel(
    qkv_ptr,
    q_norm_w_ptr,
    k_norm_w_ptr,
    cos_sin_ptr,
    pos_ptr,
    axis_map_ptr,
    q_out_ptr,
    gate_out_ptr,
    k_out_ptr,
    v_out_ptr,
    num_tokens,
    qkv_stride,
    pos_stride,
    eps,
    HAS_GATE: tl.constexpr,
    IS_3D_POS: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF_R: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    d_offs = tl.arange(0, HEAD_DIM)
    pass_mask = d_offs >= ROTARY_DIM
    r_offs = tl.arange(0, HALF_R)

    q_w = 1.0 + tl.load(q_norm_w_ptr + d_offs).to(tl.float32)
    q_w1 = 1.0 + tl.load(q_norm_w_ptr + r_offs).to(tl.float32)
    q_w2 = 1.0 + tl.load(q_norm_w_ptr + HALF_R + r_offs).to(tl.float32)
    k_w = 1.0 + tl.load(k_norm_w_ptr + d_offs).to(tl.float32)
    k_w1 = 1.0 + tl.load(k_norm_w_ptr + r_offs).to(tl.float32)
    k_w2 = 1.0 + tl.load(k_norm_w_ptr + HALF_R + r_offs).to(tl.float32)
    if IS_3D_POS:
        axis_map = tl.load(axis_map_ptr + r_offs)

    q_total_dim = (2 * HQ if HAS_GATE else HQ) * HEAD_DIM
    k_base_col = q_total_dim
    v_base_col = q_total_dim + HKV * HEAD_DIM
    heads_per_tok = HQ + HKV
    total_work = num_tokens * heads_per_tok

    work = pid
    while work < total_work:
        t = work // heads_per_tok
        h_idx = work - t * heads_per_tok
        qkv_row = t * qkv_stride

        if IS_3D_POS:
            p0 = tl.load(pos_ptr + t)
            p1 = tl.load(pos_ptr + pos_stride + t)
            p2 = tl.load(pos_ptr + 2 * pos_stride + t)
            pos = tl.where(axis_map == 0, p0, tl.where(axis_map == 1, p1, p2))
            cs_idx = pos * ROTARY_DIM + r_offs
            cos_h = tl.load(cos_sin_ptr + cs_idx).to(tl.float32)
            sin_h = tl.load(cos_sin_ptr + cs_idx + HALF_R).to(tl.float32)
        else:
            pos = tl.load(pos_ptr + t)
            cs_base = pos * ROTARY_DIM
            cos_h = tl.load(cos_sin_ptr + cs_base + r_offs).to(tl.float32)
            sin_h = tl.load(cos_sin_ptr + cs_base + HALF_R + r_offs).to(tl.float32)

        if h_idx < HQ:
            if HAS_GATE:
                q_col = h_idx * (2 * HEAD_DIM)
                g_val = tl.load(qkv_ptr + qkv_row + q_col + HEAD_DIM + d_offs)
                tl.store(gate_out_ptr + (t * HQ + h_idx) * HEAD_DIM + d_offs, g_val)
            else:
                q_col = h_idx * HEAD_DIM
            x = tl.load(qkv_ptr + qkv_row + q_col + d_offs).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps)
            out_base = (t * HQ + h_idx) * HEAD_DIM
            if ROTARY_DIM < HEAD_DIM:
                tl.store(q_out_ptr + out_base + d_offs, x * rstd * q_w, mask=pass_mask)
            xr1 = tl.load(qkv_ptr + qkv_row + q_col + r_offs).to(tl.float32) * rstd * q_w1
            xr2 = tl.load(qkv_ptr + qkv_row + q_col + HALF_R + r_offs).to(tl.float32) * rstd * q_w2
            tl.store(q_out_ptr + out_base + r_offs, xr1 * cos_h - xr2 * sin_h)
            tl.store(q_out_ptr + out_base + HALF_R + r_offs, xr2 * cos_h + xr1 * sin_h)
        else:
            hk = h_idx - HQ
            k_col = k_base_col + hk * HEAD_DIM
            xk = tl.load(qkv_ptr + qkv_row + k_col + d_offs).to(tl.float32)
            rstd_k = tl.rsqrt(tl.sum(xk * xk, axis=0) / HEAD_DIM + eps)
            k_out_base = (t * HKV + hk) * HEAD_DIM
            if ROTARY_DIM < HEAD_DIM:
                tl.store(k_out_ptr + k_out_base + d_offs, xk * rstd_k * k_w, mask=pass_mask)
            kr1 = tl.load(qkv_ptr + qkv_row + k_col + r_offs).to(tl.float32) * rstd_k * k_w1
            kr2 = tl.load(qkv_ptr + qkv_row + k_col + HALF_R + r_offs).to(tl.float32) * rstd_k * k_w2
            tl.store(k_out_ptr + k_out_base + r_offs, kr1 * cos_h - kr2 * sin_h)
            tl.store(k_out_ptr + k_out_base + HALF_R + r_offs, kr2 * cos_h + kr1 * sin_h)
            v_val = tl.load(qkv_ptr + qkv_row + v_base_col + hk * HEAD_DIM + d_offs)
            tl.store(v_out_ptr + k_out_base + d_offs, v_val)

        work += NUM_PROGS


def triton_qwen35_split_qkv_gemma_norm_partial_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    attn_output_gate: bool,
    mrope_section: tuple[int, ...] = (),
    mrope_interleaved: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor] | None:
    """Fuse Qwen3.5 QKV(G) split, GemmaRMSNorm, partial 1D/3D mRoPE, and V copy.

    Returns ``(q, gate, k, v)`` of shapes ``[T, HQ*D]``, ``[T, HQ*D] | None``,
    ``[T, HKV*D]``, ``[T, HKV*D]``, or ``None`` when ineligible.
    """
    is_3d = positions.ndim == 2
    q_mult = 2 if attn_output_gate else 1
    expected_cols = (q_mult * num_heads + 2 * num_kv_heads) * head_dim
    if (
        qkv.device.type not in ("npu", "privateuseone")
        or qkv.ndim != 2
        or qkv.shape[0] <= 0
        or qkv.shape[1] != expected_cols
        or qkv.stride(1) != 1
        or qkv.dtype not in (torch.bfloat16, torch.float16)
        or positions.device != qkv.device
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.ndim not in (1, 2)
        or positions.stride(-1) != 1
        or positions.shape[-1] != qkv.shape[0]
        or (is_3d and (positions.shape[0] != 3 or len(mrope_section) != 3))
        or q_norm_weight.device != qkv.device
        or k_norm_weight.device != qkv.device
        or cos_sin_cache.device != qkv.device
        or q_norm_weight.shape != (head_dim,)
        or k_norm_weight.shape != (head_dim,)
        or not q_norm_weight.is_contiguous()
        or not k_norm_weight.is_contiguous()
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != rotary_dim
        or not cos_sin_cache.is_contiguous()
        or not _is_power_of_two(head_dim)
        or not _is_power_of_two(rotary_dim)
        or head_dim > 512
        or rotary_dim < 2
        or rotary_dim > head_dim
    ):
        return None

    num_tokens = int(qkv.shape[0])
    total_work = num_tokens * (num_heads + num_kv_heads)
    if total_work > _MAX_EAGER_HEAD_ROWS and not _is_graph_capturing():
        return None

    half_r = rotary_dim // 2
    axis_map = (
        _get_axis_map(qkv.device, half_r, tuple(mrope_section), bool(mrope_interleaved)) if is_3d else q_norm_weight
    )
    q_out = torch.empty((num_tokens, num_heads * head_dim), dtype=qkv.dtype, device=qkv.device)
    gate_out = (
        torch.empty((num_tokens, num_heads * head_dim), dtype=qkv.dtype, device=qkv.device)
        if attn_output_gate
        else q_out
    )
    k_out = torch.empty((num_tokens, num_kv_heads * head_dim), dtype=qkv.dtype, device=qkv.device)
    v_out = torch.empty((num_tokens, num_kv_heads * head_dim), dtype=qkv.dtype, device=qkv.device)

    num_progs = min(total_work, _MAX_PERSISTENT_PROGS)
    _qwen35_qkv_gemma_partial_rope_kernel[(num_progs,)](
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        axis_map,
        q_out,
        gate_out,
        k_out,
        v_out,
        num_tokens,
        qkv.stride(0),
        positions.stride(0) if is_3d else 0,
        float(eps),
        HAS_GATE=attn_output_gate,
        IS_3D_POS=is_3d,
        HQ=num_heads,
        HKV=num_kv_heads,
        HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_dim,
        HALF_R=half_r,
        NUM_PROGS=num_progs,
    )
    return q_out, (gate_out if attn_output_gate else None), k_out, v_out
