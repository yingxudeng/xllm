"""Tests for Ascend Triton DCP KVShardLayout slot localization and packing."""

from __future__ import annotations

import pytest
import torch

from xllm.python.attention.kv_shard_layout import KVShardLayout


def _ref_localize(layout: KVShardLayout, logical_slots: torch.Tensor) -> torch.Tensor:
    valid_slots = logical_slots >= 0
    safe_slots = logical_slots.clamp_min(0)
    logical_offsets = torch.remainder(safe_slots, layout.logical_block_size)
    owner_ranks = torch.div(logical_offsets, layout.physical_block_size, rounding_mode="floor")
    owned_slots = valid_slots & (owner_ranks == layout.dcp_rank)
    logical_block_ids = torch.div(safe_slots, layout.logical_block_size, rounding_mode="floor")
    local_offsets = torch.remainder(logical_offsets, layout.physical_block_size)
    local_slots = logical_block_ids * layout.physical_block_size + local_offsets
    return torch.where(owned_slots, local_slots, torch.full_like(local_slots, layout.INVALID_SLOT))


def _ref_pack_owned(layout: KVShardLayout, logical_slots: torch.Tensor) -> torch.Tensor:
    localized = _ref_localize(layout, logical_slots)
    width = int(localized.shape[-1])
    original_order = torch.arange(width, dtype=torch.float32, device=localized.device).expand_as(localized)
    pack_keys = original_order + (localized < 0).to(torch.float32) * width
    pack_order = torch.sort(pack_keys, dim=-1).indices
    return torch.gather(localized, dim=-1, index=pack_order.to(torch.int32))


def test_dcp_kv_shard_cpu_reference() -> None:
    layout = KVShardLayout(physical_block_size=128, dcp_size=4, dcp_rank=2)
    slots = torch.randint(-64, 4096, (4, 256), dtype=torch.int32)
    assert torch.equal(layout.localize_slots(slots), _ref_localize(layout, slots))
    assert torch.equal(layout.pack_owned_slots(slots), _ref_pack_owned(layout, slots))


def test_dcp_kv_shard_npu_triton_parity_and_fallbacks() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU not available")

    device = torch.device("npu:0")
    torch.manual_seed(0)
    for dtype in (torch.int32, torch.int64):
        for pbs, dcp_size, dcp_rank in ((128, 4, 0), (128, 4, 2), (64, 8, 7), (128, 1, 0)):
            layout = KVShardLayout(physical_block_size=pbs, dcp_size=dcp_size, dcp_rank=dcp_rank)
            for shape in ((1, 2048), (16, 2051), (2, 3, 129)):
                slots = torch.randint(-128, 65536, shape, dtype=dtype, device=device)
                assert torch.equal(layout.localize_slots(slots), _ref_localize(layout, slots))
                assert torch.equal(layout.pack_owned_slots(slots), _ref_pack_owned(layout, slots))

    # Non-power-of-two dcp_size & empty tensor fallbacks.
    layout_np2 = KVShardLayout(physical_block_size=128, dcp_size=3, dcp_rank=1)
    slots_np2 = torch.randint(-32, 4096, (4, 256), dtype=torch.int32, device=device)
    assert torch.equal(layout_np2.localize_slots(slots_np2), _ref_localize(layout_np2, slots_np2))
    assert torch.equal(layout_np2.pack_owned_slots(slots_np2), _ref_pack_owned(layout_np2, slots_np2))

    layout_p2 = KVShardLayout(physical_block_size=128, dcp_size=4, dcp_rank=0)
    empty = torch.empty((0, 64), dtype=torch.int32, device=device)
    assert torch.equal(layout_p2.localize_slots(empty), _ref_localize(layout_p2, empty))
    assert torch.equal(layout_p2.pack_owned_slots(empty), _ref_pack_owned(layout_p2, empty))
