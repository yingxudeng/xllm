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

"""Reusable NPU auxiliary streams shared across model implementations."""

from __future__ import annotations

import torch

_SHARED_EXPERT_STREAMS: dict[tuple[str, int | None], torch.npu.Stream] = {}
_GATE_STREAMS: dict[tuple[str, int | None], torch.npu.Stream] = {}
_VAE_AUDIO_STREAMS: dict[tuple[str, int | None], torch.npu.Stream] = {}


def _cached_stream(
    cache: dict[tuple[str, int | None], torch.npu.Stream],
    device: torch.device,
) -> torch.npu.Stream:
    key = (device.type, device.index)
    stream = cache.get(key)
    if stream is None:
        stream = torch.npu.Stream(device=device)
        cache[key] = stream
    return stream


def shared_expert_stream(device: torch.device) -> torch.npu.Stream:
    """Lazily return the shared-expert stream for an indexed NPU device."""
    return _cached_stream(_SHARED_EXPERT_STREAMS, device)


def release_shared_expert_stream(device: torch.device) -> None:
    """Drop the cached shared-expert stream for ``device``."""
    _SHARED_EXPERT_STREAMS.pop((device.type, device.index), None)


def gate_stream(device: torch.device) -> torch.npu.Stream:
    """Lazily return the attention-gate stream for an indexed NPU device."""
    return _cached_stream(_GATE_STREAMS, device)


def release_gate_stream(device: torch.device) -> None:
    """Drop the cached attention-gate stream for ``device``."""
    _GATE_STREAMS.pop((device.type, device.index), None)


def vae_audio_stream(device: torch.device) -> torch.npu.Stream:
    """Lazily return the audio-VAE stream that overlaps video VAE decode.

    One stream per device is reused across requests: a stream per request
    would retain a separate allocator pool for every decoded video.
    """
    return _cached_stream(_VAE_AUDIO_STREAMS, device)
