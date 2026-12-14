"""Ascend NPU Triton kernels for DCP KVShardLayout slot localization and pack-key fusion."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_DEFAULT_NUM_CORES = 48
_LOCALIZE_BLOCK = 2048
_PACK_BLOCK_W = 1024


@triton.jit
def _localize_slots_pow2_kernel(
    in_ptr,
    out_ptr,
    total,
    dcp_rank,
    PBS_SHIFT: tl.constexpr,
    DCP_MASK: tl.constexpr,
    PBS_MASK: tl.constexpr,
    LBS_SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    num_tiles = tl.cdiv(total, BLOCK)

    for tile in range(pid, num_tiles, num_progs):
        idx = tile * BLOCK + offs
        m = idx < total
        s = tl.load(in_ptr + idx, mask=m, other=-1)
        valid = s >= 0
        safe = tl.where(valid, s, 0)
        owner = (safe >> PBS_SHIFT) & DCP_MASK
        owned = valid & (owner == dcp_rank)
        loc = ((safe >> LBS_SHIFT) << PBS_SHIFT) | (safe & PBS_MASK)
        res = tl.where(owned, loc, -1).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + idx, res, mask=m)


@triton.jit
def _localize_and_pack_keys_pow2_kernel(
    in_ptr,
    loc_ptr,
    keys_ptr,
    num_rows,
    width,
    dcp_rank,
    PBS_SHIFT: tl.constexpr,
    DCP_MASK: tl.constexpr,
    PBS_MASK: tl.constexpr,
    LBS_SHIFT: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    w_offs = tl.arange(0, BLOCK_W)
    w_tiles = tl.cdiv(width, BLOCK_W)
    total_tasks = num_rows * w_tiles
    width_f = width.to(tl.float32)

    for task in range(pid, total_tasks, num_progs):
        r = task // w_tiles
        wt = task - r * w_tiles
        cols = wt * BLOCK_W + w_offs
        m = cols < width
        base = r * width + cols
        s = tl.load(in_ptr + base, mask=m, other=-1)
        valid = s >= 0
        safe = tl.where(valid, s, 0)
        owner = (safe >> PBS_SHIFT) & DCP_MASK
        owned = valid & (owner == dcp_rank)
        loc = ((safe >> LBS_SHIFT) << PBS_SHIFT) | (safe & PBS_MASK)
        res = tl.where(owned, loc, -1).to(loc_ptr.dtype.element_ty)
        tl.store(loc_ptr + base, res, mask=m)
        key = cols.to(tl.float32) + tl.where(owned, 0.0, width_f)
        tl.store(keys_ptr + base, key, mask=m)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def supports_triton_dcp_slot_ops(
    logical_slots: torch.Tensor,
    physical_block_size: int,
    dcp_size: int,
) -> bool:
    """Return whether power-of-two Ascend Triton DCP slot kernels support this tensor."""
    return (
        logical_slots.device.type == "npu"
        and logical_slots.dtype in (torch.int32, torch.int64)
        and logical_slots.numel() > 0
        and logical_slots.is_contiguous()
        and _is_power_of_two(physical_block_size)
        and _is_power_of_two(dcp_size)
    )


def triton_localize_slots(
    logical_slots: torch.Tensor,
    physical_block_size: int,
    dcp_size: int,
    dcp_rank: int,
) -> torch.Tensor:
    """Map logical paged-KV slots onto this DCP rank via bitwise shifts and masks."""
    flat = logical_slots.reshape(-1)
    out = torch.empty_like(flat)
    total = flat.numel()
    pbs_shift = physical_block_size.bit_length() - 1
    dcp_shift = dcp_size.bit_length() - 1
    grid = (min(_DEFAULT_NUM_CORES, (total + _LOCALIZE_BLOCK - 1) // _LOCALIZE_BLOCK),)
    _localize_slots_pow2_kernel[grid](
        flat,
        out,
        total,
        int(dcp_rank),
        PBS_SHIFT=pbs_shift,
        DCP_MASK=dcp_size - 1,
        PBS_MASK=physical_block_size - 1,
        LBS_SHIFT=pbs_shift + dcp_shift,
        BLOCK=_LOCALIZE_BLOCK,
    )
    return out.view_as(logical_slots)


def triton_pack_owned_slots(
    logical_slots: torch.Tensor,
    physical_block_size: int,
    dcp_size: int,
    dcp_rank: int,
) -> torch.Tensor:
    """Fused slot localization + stable sort-key generation followed by pack sort/gather."""
    width = int(logical_slots.shape[-1])
    flat = logical_slots.reshape(-1, width)
    num_rows = flat.shape[0]
    localized = torch.empty_like(flat)
    pack_keys = torch.empty((num_rows, width), dtype=torch.float32, device=logical_slots.device)
    pbs_shift = physical_block_size.bit_length() - 1
    dcp_shift = dcp_size.bit_length() - 1
    w_tiles = (width + _PACK_BLOCK_W - 1) // _PACK_BLOCK_W
    grid = (min(_DEFAULT_NUM_CORES, num_rows * w_tiles),)
    _localize_and_pack_keys_pow2_kernel[grid](
        flat,
        localized,
        pack_keys,
        num_rows,
        width,
        int(dcp_rank),
        PBS_SHIFT=pbs_shift,
        DCP_MASK=dcp_size - 1,
        PBS_MASK=physical_block_size - 1,
        LBS_SHIFT=pbs_shift + dcp_shift,
        BLOCK_W=_PACK_BLOCK_W,
    )
    pack_order = torch.sort(pack_keys, dim=-1).indices
    return torch.gather(localized, dim=-1, index=pack_order.to(torch.int32)).view_as(logical_slots)
