# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import math

import pytest
import torch

from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend
from xllm.python.kernels_npu.attention import FiaVisibility
from xllm.python.platform import current_platform


def test_device_length_query_layout_selects_bsnd_only_for_multi_token() -> None:
    backend = object.__new__(NpuPagedAttentionBackend)
    backend.num_heads = 16
    backend.head_dim = 256

    q_single = torch.randn(4, 16, 256)
    q_bnsd, layout_single = backend._device_length_query_and_layout(q_single, num_requests=4, query_width=1)
    assert layout_single == "BNSD"
    assert q_bnsd.shape == (4, 16, 1, 256)
    assert q_bnsd.data_ptr() == q_single.data_ptr()
    assert backend._flatten_device_length_output(q_bnsd, 4, layout_single).shape == (4, 16 * 256)

    q_multi = torch.randn(4 * 4, 16, 256)
    q_bsnd, layout_multi = backend._device_length_query_and_layout(q_multi, num_requests=4, query_width=4)
    assert layout_multi == "BSND"
    assert q_bsnd.shape == (4, 4, 16, 256)
    assert q_bsnd.is_contiguous()
    assert q_bsnd.data_ptr() == q_multi.data_ptr()
    assert backend._flatten_device_length_output(q_bsnd, 16, layout_multi).shape == (16, 16 * 256)


def test_fia_visibility_live_and_workspace_match_between_bsnd_and_bnsd() -> None:
    vis_bnsd = FiaVisibility(torch.device("cpu"))
    vis_bsnd = FiaVisibility(torch.device("cpu"))
    kv_lengths = torch.tensor([10, 23, 7], dtype=torch.int32)
    q_bsnd = torch.empty(3, 4, 8, 64)
    q_bnsd = q_bsnd.transpose(1, 2).contiguous()

    mask_bnsd = vis_bnsd.live(q_bnsd, kv_lengths, 32, causal=True, input_layout="BNSD")["atten_mask"]
    mask_bsnd = vis_bsnd.live(q_bsnd, kv_lengths, 32, causal=True, input_layout="BSND")["atten_mask"]
    assert torch.equal(mask_bnsd, mask_bsnd)
    assert mask_bsnd.shape == (3, 1, 4, 32)

    ws_bnsd = FiaVisibility.workspace(q_bnsd, 32, input_layout="BNSD")["atten_mask"]
    ws_bsnd = FiaVisibility.workspace(q_bsnd, 32, input_layout="BSND")["atten_mask"]
    assert ws_bnsd.shape == ws_bsnd.shape == (3, 1, 4, 32)


@pytest.mark.skipif(not current_platform.is_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize(("num_heads", "num_kv_heads", "head_dim"), [(16, 2, 256), (32, 4, 128), (16, 1, 256)])
def test_npu_device_length_bsnd_matches_bnsd_bit_exact(num_heads: int, num_kv_heads: int, head_dim: int) -> None:
    import torch_npu

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    batch, width, block_size, kv_cap = 4, 4, 128, 512
    blocks_per_seq = kv_cap // block_size
    scale = 1.0 / math.sqrt(head_dim)

    q_3d = torch.randn(batch * width, num_heads, head_dim, dtype=torch.bfloat16, device=device)
    k_flat = torch.randn(
        batch * blocks_per_seq + 2, block_size, num_kv_heads * head_dim, dtype=torch.bfloat16, device=device
    )
    v_flat = torch.randn_like(k_flat)
    block_table = torch.arange(batch * blocks_per_seq, dtype=torch.int32, device=device).view(batch, blocks_per_seq)
    kv_lengths = torch.tensor([129, 257, 400, 505], dtype=torch.int32, device=device)

    vis = FiaVisibility(device)
    q_bnsd = q_3d.view(batch, width, num_heads, head_dim).transpose(1, 2).contiguous()
    q_bsnd = q_3d.view(batch, width, num_heads, head_dim)
    mask_bnsd = vis.live(q_bnsd, kv_lengths, kv_cap, causal=True, input_layout="BNSD")["atten_mask"]
    mask_bsnd = vis.live(q_bsnd, kv_lengths, kv_cap, causal=True, input_layout="BSND")["atten_mask"]
    assert torch.equal(mask_bnsd, mask_bsnd)

    fia = torch.ops.npu.npu_fused_infer_attention_score
    out_bnsd, _ = fia.default(
        q_bnsd,
        k_flat,
        v_flat,
        atten_mask=mask_bnsd,
        block_table=block_table,
        block_size=block_size,
        actual_seq_lengths=[width] * batch,
        actual_seq_lengths_kv=[kv_cap] * batch,
        num_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        scale=scale,
        input_layout="BNSD",
        softmax_lse_flag=False,
    )
    out_bsnd, _ = fia.default(
        q_bsnd,
        k_flat,
        v_flat,
        atten_mask=mask_bsnd,
        block_table=block_table,
        block_size=block_size,
        actual_seq_lengths=[width] * batch,
        actual_seq_lengths_kv=[kv_cap] * batch,
        num_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        scale=scale,
        input_layout="BSND",
        softmax_lse_flag=False,
    )
    torch.testing.assert_close(
        out_bsnd.reshape(batch * width, num_heads * head_dim),
        out_bnsd.transpose(1, 2).reshape(batch * width, num_heads * head_dim),
        atol=0.0,
        rtol=0.0,
    )
