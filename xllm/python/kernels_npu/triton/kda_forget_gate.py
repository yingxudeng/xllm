"""Fused KDA forget-gate decay Triton kernel for GLM-5.3-Flash on Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NUM_VECTOR_CORES = 48
_MIN_EAGER_BOUNDED_NUMEL = 8_000_000
_MIN_EAGER_UNBOUNDED_NUMEL = 4_000_000


@triton.jit
def _kda_forget_gate_hoisted_kernel(
    raw_ptr,
    dt_bias_ptr,
    a_log_ptr,
    out_ptr,
    num_tokens,
    num_heads,
    raw_stride_t,
    raw_stride_h,
    out_stride_t,
    out_stride_h,
    lower_bound,
    HAS_BOUND: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    h_blocks = tl.cdiv(num_heads, BLOCK_H)
    h_base = tl.arange(0, BLOCK_H)
    d_offs = tl.arange(0, HEAD_DIM)

    # Hoist A_log and dt_bias once per VectorCore for its assigned head-block slice.
    cores_per_hb = tl.maximum(num_progs // h_blocks, 1)
    hb = pid // cores_per_hb
    if hb >= h_blocks:
        return
    sub_id = pid - hb * cores_per_hb
    hs = hb * BLOCK_H + h_base
    h_mask = hs < num_heads

    a_log = tl.load(a_log_ptr + hs, mask=h_mask, other=0.0).to(tl.float32)
    decay_rate = tl.exp(a_log)[:, None]
    dt_bias = tl.load(
        dt_bias_ptr + hs[:, None] * HEAD_DIM + d_offs[None, :],
        mask=h_mask[:, None],
        other=0.0,
    ).to(tl.float32)

    for t in range(sub_id, num_tokens, cores_per_hb):
        raw = tl.load(
            raw_ptr + t * raw_stride_t + hs[:, None] * raw_stride_h + d_offs[None, :],
            mask=h_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        g = raw + dt_bias
        if HAS_BOUND:
            out = lower_bound * tl.sigmoid(decay_rate * g)
        else:
            sp = tl.where(g > 20.0, g, tl.log(1.0 + tl.exp(tl.where(g > 20.0, 0.0, g))))
            out = -decay_rate * sp
        tl.store(
            out_ptr + t * out_stride_t + hs[:, None] * out_stride_h + d_offs[None, :],
            out,
            mask=h_mask[:, None],
        )


def supports_triton_kda_forget_gate(
    raw: torch.Tensor,
    dt_bias: torch.Tensor,
    a_log: torch.Tensor,
    lower_bound: float | None,
    *,
    in_graph: bool,
) -> bool:
    """Return True when inputs match the fused NPU Triton KDA forget-gate contract."""
    if raw.device.type != "npu" or raw.numel() == 0 or raw.ndim < 3:
        return False
    if dt_bias.device != raw.device or a_log.device != raw.device:
        return False
    if not in_graph:
        min_numel = _MIN_EAGER_UNBOUNDED_NUMEL if lower_bound is None else _MIN_EAGER_BOUNDED_NUMEL
        if raw.numel() < min_numel:
            return False
    num_heads, head_dim = raw.shape[-2], raw.shape[-1]
    if head_dim <= 0 or head_dim > 256 or (head_dim & (head_dim - 1)) != 0:
        return False
    if dt_bias.numel() != num_heads * head_dim or a_log.numel() != num_heads:
        return False
    if raw.stride(-1) != 1 or not dt_bias.is_contiguous() or not a_log.is_contiguous():
        return False
    return raw.dtype in (torch.bfloat16, torch.float16, torch.float32)


def triton_kda_forget_gate(
    raw: torch.Tensor,
    dt_bias: torch.Tensor,
    a_log: torch.Tensor,
    lower_bound: float | None,
) -> torch.Tensor:
    """Compute bounded sigmoid or unbounded softplus KDA forget decay in one NPU Triton pass."""
    orig_shape = raw.shape
    num_heads, head_dim = orig_shape[-2], orig_shape[-1]
    flat = raw.reshape(-1, num_heads, head_dim)
    num_tokens = flat.shape[0]
    out = torch.empty((num_tokens, num_heads, head_dim), dtype=torch.float32, device=raw.device)
    block_h = min(16, triton.next_power_of_2(num_heads))
    h_blocks = triton.cdiv(num_heads, block_h)
    num_progs = min(_NUM_VECTOR_CORES, h_blocks * max(num_tokens, 1))
    if num_progs >= h_blocks:
        num_progs = (num_progs // h_blocks) * h_blocks
    _kda_forget_gate_hoisted_kernel[(num_progs,)](
        flat,
        dt_bias,
        a_log,
        out,
        num_tokens,
        num_heads,
        flat.stride(0),
        flat.stride(1),
        out.stride(0),
        out.stride(1),
        float(lower_bound) if lower_bound is not None else 0.0,
        HAS_BOUND=lower_bound is not None,
        HEAD_DIM=head_dim,
        BLOCK_H=block_h,
    )
    return out.view(orig_shape)
