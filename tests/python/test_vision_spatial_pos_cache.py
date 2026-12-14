"""Tests for bounded LRU caching of vision_spatial_position_ids across VLM models."""

from __future__ import annotations

import pytest
import torch

from xllm.python.models import base


def _ref_spatial_position_ids(
    patch_height: int, patch_width: int, merge_size: int, device: torch.device
) -> torch.Tensor:
    vertical = torch.arange(patch_height, device=device).unsqueeze(1).expand(-1, patch_width)
    horizontal = torch.arange(patch_width, device=device).unsqueeze(0).expand(patch_height, -1)
    ids = torch.stack((vertical, horizontal), dim=-1)
    merged_shape = (patch_height // merge_size, merge_size, patch_width // merge_size, merge_size, 2)
    return ids.reshape(merged_shape).transpose(1, 2).reshape(-1, 2)


def test_vision_spatial_position_ids_cache_hit_and_lru_bound() -> None:
    base._VISION_SPATIAL_POS_CACHE.clear()
    cpu = torch.device("cpu")
    first = base.vision_spatial_position_ids(16, 24, 2, cpu)
    second = base.vision_spatial_position_ids(16, 24, 2, cpu)
    assert second is first
    assert torch.equal(first, _ref_spatial_position_ids(16, 24, 2, cpu))

    # Bound check: inserting more than _VISION_SPATIAL_POS_CACHE_MAX keys evicts LRU entries.
    for i in range(1, base._VISION_SPATIAL_POS_CACHE_MAX + 10):
        base.vision_spatial_position_ids(2 * i, 2, 2, cpu)
    assert len(base._VISION_SPATIAL_POS_CACHE) == base._VISION_SPATIAL_POS_CACHE_MAX
    base._VISION_SPATIAL_POS_CACHE.clear()


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")
def test_vision_spatial_position_ids_npu_bit_exact() -> None:
    base._VISION_SPATIAL_POS_CACHE.clear()
    device = torch.device("npu:0")
    for h, w, m in ((28, 28, 2), (32, 32, 2), (64, 64, 2)):
        first = base.vision_spatial_position_ids(h, w, m, device)
        second = base.vision_spatial_position_ids(h, w, m, device)
        assert second is first
        assert torch.equal(first, _ref_spatial_position_ids(h, w, m, device))
    base._VISION_SPATIAL_POS_CACHE.clear()
