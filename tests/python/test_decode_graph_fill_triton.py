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
from pathlib import Path

import pytest
import torch


def _load_triton_module():
    path = Path(__file__).resolve().parents[2] / "xllm/python/kernels_npu/triton/decode_graph_fill.py"
    spec = importlib.util.spec_from_file_location("decode_graph_fill_standalone", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def test_triton_decode_graph_fill_cpu_fallback() -> None:
    mod = _load_triton_module()
    z = torch.zeros(4, dtype=torch.int32)
    t = torch.zeros((4, 8), dtype=torch.int32)
    assert mod.triton_fill_decode_graph_entry(z, z[:2], z, z[:2], z, z[:2], z, z[:2], t, t[:2, :4], 4, 128, 1) is False
    assert mod.triton_fill_table_and_slots(t, t[:2, :4], z, z[:2], 0) is False


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_triton_decode_graph_fill_npu_bit_exact() -> None:
    mod = _load_triton_module()
    device = torch.device("npu")
    torch.manual_seed(61)

    # 1. Full 14-op decode entry fill across seq_count=1 (unmasked) and seq_count>1 (kv_len masked), int32 & int64.
    for seq_count, padded_seqs, w, pages, src_cols, dst_cols, id_dtype in (
        (1, 4, 1, 16, 32, 256, torch.int32),
        (4, 8, 4, 64, 128, 512, torch.int64),
        (17, 32, 4, 129, 256, 1024, torch.int32),
        (32, 32, 1, 256, 256, 1024, torch.int32),
    ):
        bsz, pbsz = seq_count * w, padded_seqs * w
        page_size = 128
        in_ids = torch.randint(0, 100000, (bsz,), dtype=id_dtype, device=device)
        in_pos = torch.randint(0, 32768, (bsz,), dtype=id_dtype, device=device)
        in_slots = torch.randint(0, 65536, (bsz,), dtype=torch.int32, device=device)
        in_lens = torch.randint(1, pages * page_size + 1, (seq_count,), dtype=torch.int32, device=device)
        in_table = torch.randint(1, 4096, (seq_count, src_cols), dtype=torch.int32, device=device)

        st_ids_r = torch.full((pbsz,), 99, dtype=id_dtype, device=device)
        st_pos_r = torch.full((pbsz,), 99, dtype=id_dtype, device=device)
        st_slots_r = torch.full((pbsz,), 99, dtype=torch.int32, device=device)
        st_lens_r = torch.full((padded_seqs,), 99, dtype=torch.int32, device=device)
        st_table_r = torch.full((padded_seqs, dst_cols), 99, dtype=torch.int32, device=device)

        st_ids_t = st_ids_r.clone()
        st_pos_t = st_pos_r.clone()
        st_slots_t = st_slots_r.clone()
        st_lens_t = st_lens_r.clone()
        st_table_t = st_table_r.clone()

        # Reference 14-op path
        st_ids_r[:bsz].copy_(in_ids)
        st_pos_r[:bsz].copy_(in_pos)
        st_ids_r[bsz:].zero_()
        st_pos_r[bsz:].zero_()
        st_slots_r[:bsz].copy_(in_slots)
        st_slots_r[bsz:].fill_(-1)
        st_table_r[:seq_count, :pages].copy_(in_table[:, :pages])
        if seq_count > 1:
            columns = torch.arange(pages, dtype=torch.int32, device=device)
            st_table_r[:seq_count, :pages].masked_fill_(columns * page_size >= in_lens[:, None], 0)
        st_table_r[:seq_count, pages:].zero_()
        st_table_r[seq_count:].zero_()
        st_lens_r[:seq_count].copy_(in_lens)
        st_lens_r[seq_count:].fill_(w)

        ok = mod.triton_fill_decode_graph_entry(
            st_ids_t,
            in_ids,
            st_pos_t,
            in_pos,
            st_slots_t,
            in_slots,
            st_lens_t,
            in_lens,
            st_table_t,
            in_table,
            pages,
            page_size,
            w,
        )
        assert ok is True
        assert torch.equal(st_ids_t, st_ids_r)
        assert torch.equal(st_pos_t, st_pos_r)
        assert torch.equal(st_slots_t, st_slots_r)
        assert torch.equal(st_lens_t, st_lens_r)
        assert torch.equal(st_table_t, st_table_r)

    # 2. Mirrored shared Full-Attention table + slots fill (including non-zero pad_page and src_cols > dst_cols).
    for num_reqs, padded_reqs, src_cols, dst_cols, w, pad_page in (
        (1, 4, 64, 256, 1, 0),
        (5, 8, 128, 512, 4, 7),
        (16, 32, 1200, 1024, 4, 3),
        (32, 32, 512, 1024, 1, 0),
    ):
        bsz, pbsz = num_reqs * w, padded_reqs * w
        src_t = torch.randint(0, 4096, (num_reqs, src_cols), dtype=torch.int32, device=device)
        src_s = torch.randint(0, 65536, (bsz,), dtype=torch.int32, device=device)
        dst_tr = torch.full((padded_reqs, dst_cols), 999, dtype=torch.int32, device=device)
        dst_sr = torch.full((pbsz,), 999, dtype=torch.int32, device=device)
        dst_tt = dst_tr.clone()
        dst_st = dst_sr.clone()

        copy_cols = min(src_cols, dst_cols)
        dst_tr[:num_reqs, :copy_cols].copy_(src_t[:, :copy_cols])
        dst_tr[:num_reqs, copy_cols:].fill_(pad_page)
        dst_sr[:bsz].copy_(src_s)
        if pbsz > bsz:
            dst_tr[num_reqs:].fill_(pad_page)
            dst_sr[bsz:].fill_(-1)

        ok = mod.triton_fill_table_and_slots(dst_tt, src_t, dst_st, src_s, pad_page)
        assert ok is True
        assert torch.equal(dst_tt, dst_tr)
        assert torch.equal(dst_st, dst_sr)
