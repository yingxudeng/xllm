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

"""Fused Ascend NPU helpers for ACL graph DP mask preparation."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl

_MAX_BLOCK_B = 1024
_MIN_EPLB_TRITON_DP = 4
_PINNED_RING_SLOTS = 2


@triton.jit
def _eplb_scatter_dp_mask_kernel(
    dst_ptr,
    src_ptr,
    counts_ptr,
    src_offsets_ptr,
    dp_size: tl.constexpr,
    bucket: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    rank = tl.program_id(0)
    if rank >= dp_size:
        return
    cnt = tl.load(counts_ptr + rank)
    src_off = tl.load(src_offsets_ptr + rank)
    dst_base = rank * bucket
    for start in range(0, bucket, BLOCK_B):
        offs = start + tl.arange(0, BLOCK_B)
        in_bucket = offs < bucket
        in_cnt = offs < cnt
        vals = tl.load(src_ptr + src_off + offs, mask=in_cnt, other=0)
        tl.store(dst_ptr + dst_base + offs, vals, mask=in_bucket)


class _PinnedRingBuffers:
    """Two-slot pinned host ring to keep async H2D transfers race-free."""

    def __init__(self) -> None:
        self._megamoe_host: dict[int, tuple[list[torch.Tensor], int]] = {}
        self._eplb_meta: dict[tuple[torch.device, int], tuple[list[torch.Tensor], torch.Tensor, int]] = {}

    def fill_megamoe_mask(
        self,
        mask: torch.Tensor,
        token_counts: Sequence[int],
        padded_batch_size: int,
    ) -> bool:
        dp_size = len(token_counts)
        if (
            dp_size < 2
            or mask.device.type not in ("npu", "privateuseone")
            or mask.dtype != torch.int8
            or not mask.is_contiguous()
        ):
            return False
        total = mask.numel()
        entry = self._megamoe_host.get(total)
        if entry is None:
            bufs = [torch.empty(total, dtype=torch.int8, pin_memory=True) for _ in range(_PINNED_RING_SLOTS)]
            slot = 0
        else:
            bufs, slot = entry
        host_buf = bufs[slot]
        self._megamoe_host[total] = (bufs, (slot + 1) % _PINNED_RING_SLOTS)
        host_np = host_buf.numpy()
        host_np.fill(0)
        for rank, count in enumerate(token_counts):
            if count:
                start = rank * padded_batch_size
                host_np[start : start + count] = 1
        mask.copy_(host_buf, non_blocking=True)
        return True

    def scatter_eplb_dp_mask(
        self,
        destination: torch.Tensor,
        source: torch.Tensor,
        raw_counts: Sequence[int],
        bucket: int,
    ) -> bool:
        dp_size = len(raw_counts)
        if (
            dp_size < _MIN_EPLB_TRITON_DP
            or bucket <= 0
            or destination.device.type not in ("npu", "privateuseone")
            or source.device != destination.device
            or destination.dtype != source.dtype
            or not destination.is_contiguous()
            or not source.is_contiguous()
        ):
            return False
        key = (destination.device, dp_size)
        entry = self._eplb_meta.get(key)
        if entry is None:
            with torch.inference_mode(False):
                host_bufs = [
                    torch.empty(2 * dp_size, dtype=torch.int32, pin_memory=True) for _ in range(_PINNED_RING_SLOTS)
                ]
                dev_buf = torch.empty(2 * dp_size, dtype=torch.int32, device=destination.device)
            slot = 0
        else:
            host_bufs, dev_buf, slot = entry
        meta_cpu = host_bufs[slot]
        self._eplb_meta[key] = (host_bufs, dev_buf, (slot + 1) % _PINNED_RING_SLOTS)
        meta_np = meta_cpu.numpy()
        acc = 0
        for rank, count in enumerate(raw_counts):
            meta_np[rank] = count
            meta_np[dp_size + rank] = acc
            acc += count
        dev_buf.copy_(meta_cpu, non_blocking=True)
        block_b = min(triton.next_power_of_2(bucket), _MAX_BLOCK_B)
        _eplb_scatter_dp_mask_kernel[(dp_size,)](
            destination,
            source,
            dev_buf,
            dev_buf[dp_size:],
            dp_size=dp_size,
            bucket=bucket,
            BLOCK_B=block_b,
        )
        return True


_BUFFERS = _PinnedRingBuffers()


def fill_mega_moe_token_mask_npu(
    mask: torch.Tensor,
    token_counts: Sequence[int],
    padded_batch_size: int,
) -> bool:
    """Fill a DP MegaMoe token mask via a single pinned async H2D transfer."""
    return _BUFFERS.fill_megamoe_mask(mask, token_counts, padded_batch_size)


def scatter_eplb_decode_mask_npu(
    destination: torch.Tensor,
    source: torch.Tensor,
    raw_counts: Sequence[int],
    bucket: int,
) -> bool:
    """Scatter a packed DP EPLB decode mask into padded buckets in one kernel."""
    return _BUFFERS.scatter_eplb_dp_mask(destination, source, raw_counts, bucket)
