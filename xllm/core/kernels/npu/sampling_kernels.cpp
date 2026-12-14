/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <acl/acl.h>

#include <cstdint>

#include "kernel_operator.h"
#include "sampling_kernels_launcher.h"

using namespace AscendC;

namespace {

constexpr int32_t kStatsTileV = 8192;
constexpr int32_t kRandTileV = 4096;
constexpr int32_t kRecTileV = 2048;
constexpr int32_t kSfcLanes = 1024;
constexpr int32_t kVecAlign = 64;
constexpr int32_t kMaxBatchSplits = 128;
constexpr int32_t kMaxBatchWidth = 64;

constexpr float kNegLog2 = -0.6931471805599453f;
constexpr float kFltMin = 1.1754943508222875e-38f;
constexpr float kInv2Pow31 = 4.6566128730773926e-10f;  // 2^-31
constexpr float kInv2Pow24 = 5.9604644775390625e-8f;   // 2^-24
constexpr uint32_t kThreefryParity = 0x1BD11BDAu;

__aicore__ inline int32_t align_up_64(int32_t n) {
  return (n + kVecAlign - 1) & ~(kVecAlign - 1);
}

__aicore__ inline float neg_inf() { return -__builtin_huge_valf(); }

__aicore__ inline void copy_gm_to_ub_bytes(LocalTensor<uint8_t>& ub,
                                           GM_ADDR gm_addr,
                                           uint64_t byte_offset,
                                           uint32_t byte_len) {
  GlobalTensor<uint8_t> gm;
  gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gm_addr) + byte_offset);
  DataCopyPad(ub,
              gm,
              DataCopyExtParams{1, byte_len, 0, 0, 0},
              DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}

__aicore__ inline void copy_ub_to_gm_bytes(GM_ADDR gm_addr,
                                           uint64_t byte_offset,
                                           LocalTensor<uint8_t>& ub,
                                           uint32_t byte_len) {
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  GlobalTensor<uint8_t> gm;
  gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gm_addr) + byte_offset);
  DataCopyPad(gm, ub, DataCopyExtParams{1, byte_len, 0, 0, 0});
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

__aicore__ inline uint64_t load_u64_gm(GM_ADDR gm_addr,
                                       uint64_t idx,
                                       LocalTensor<uint8_t>& ub) {
  copy_gm_to_ub_bytes(ub, gm_addr, idx * sizeof(uint64_t), sizeof(uint64_t));
  return ub.ReinterpretCast<uint64_t>().GetValue(0);
}

__aicore__ inline int64_t load_i64_gm(GM_ADDR gm_addr,
                                      uint64_t idx,
                                      LocalTensor<uint8_t>& ub) {
  copy_gm_to_ub_bytes(ub, gm_addr, idx * sizeof(int64_t), sizeof(int64_t));
  return ub.ReinterpretCast<int64_t>().GetValue(0);
}

__aicore__ inline int64_t load_token_id_gm(GM_ADDR gm_addr,
                                           uint64_t idx,
                                           int32_t id_dtype,
                                           LocalTensor<uint8_t>& ub) {
  if (id_dtype == 0) {
    copy_gm_to_ub_bytes(ub, gm_addr, idx * sizeof(int32_t), sizeof(int32_t));
    return static_cast<int64_t>(ub.ReinterpretCast<int32_t>().GetValue(0));
  }
  copy_gm_to_ub_bytes(ub, gm_addr, idx * sizeof(int64_t), sizeof(int64_t));
  return ub.ReinterpretCast<int64_t>().GetValue(0);
}

__aicore__ inline float load_f32_gm(GM_ADDR gm_addr,
                                    uint64_t idx,
                                    LocalTensor<uint8_t>& ub) {
  copy_gm_to_ub_bytes(ub, gm_addr, idx * sizeof(float), sizeof(float));
  return ub.ReinterpretCast<float>().GetValue(0);
}

__aicore__ inline uint8_t load_u8_gm(GM_ADDR gm_addr,
                                     uint64_t idx,
                                     LocalTensor<uint8_t>& ub) {
  copy_gm_to_ub_bytes(ub, gm_addr, idx, 1);
  return ub.GetValue(0);
}

__aicore__ inline void store_i64_gm(GM_ADDR gm_addr,
                                    uint64_t idx,
                                    int64_t val,
                                    LocalTensor<uint8_t>& ub) {
  ub.ReinterpretCast<int64_t>().SetValue(0, val);
  copy_ub_to_gm_bytes(gm_addr, idx * sizeof(int64_t), ub, sizeof(int64_t));
}

__aicore__ inline void store_f32_gm(GM_ADDR gm_addr,
                                    uint64_t idx,
                                    float val,
                                    LocalTensor<uint8_t>& ub) {
  ub.ReinterpretCast<float>().SetValue(0, val);
  copy_ub_to_gm_bytes(gm_addr, idx * sizeof(float), ub, sizeof(float));
}

__aicore__ inline void store_f32_pair_gm(GM_ADDR gm_addr,
                                         uint64_t pair_idx,
                                         float v0,
                                         float v1,
                                         LocalTensor<uint8_t>& ub) {
  auto f = ub.ReinterpretCast<float>();
  f.SetValue(0, v0);
  f.SetValue(1, v1);
  copy_ub_to_gm_bytes(
      gm_addr, pair_idx * 2 * sizeof(float), ub, 2 * sizeof(float));
}

__aicore__ inline float scalar_exp_ub(float x, LocalTensor<float>& sbuf) {
  sbuf.SetValue(0, x);
  SetFlag<HardEvent::S_V>(EVENT_ID0);
  WaitFlag<HardEvent::S_V>(EVENT_ID0);
  Exp(sbuf, sbuf, 16);
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  return sbuf.GetValue(0);
}

__aicore__ inline float scalar_ln_ub(float x, LocalTensor<float>& sbuf) {
  sbuf.SetValue(0, x);
  SetFlag<HardEvent::S_V>(EVENT_ID0);
  WaitFlag<HardEvent::S_V>(EVENT_ID0);
  Ln(sbuf, sbuf, 16);
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  return sbuf.GetValue(0);
}

__aicore__ inline float load_scalar_logit_f32(GM_ADDR gm_addr,
                                              uint64_t elem_idx,
                                              int32_t dtype,
                                              LocalTensor<uint8_t>& raw_ub,
                                              LocalTensor<float>& f32_ub) {
  float val = neg_inf();
  if (dtype == 0) {
    copy_gm_to_ub_bytes(
        raw_ub, gm_addr, elem_idx * sizeof(float), sizeof(float));
    val = raw_ub.ReinterpretCast<float>().GetValue(0);
  } else {
    copy_gm_to_ub_bytes(
        raw_ub, gm_addr, elem_idx * sizeof(uint16_t), sizeof(uint16_t));
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    if (dtype == 1) {
      Cast(f32_ub, raw_ub.ReinterpretCast<half>(), RoundMode::CAST_NONE, 16);
    } else {
      Cast(f32_ub,
           raw_ub.ReinterpretCast<bfloat16_t>(),
           RoundMode::CAST_NONE,
           16);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    val = f32_ub.GetValue(0);
  }
  if (val != val) {
    val = neg_inf();
  }
  return val;
}

__aicore__ inline void unpack_rng_keys(uint64_t seed_val,
                                       uint64_t offset_val,
                                       GM_ADDR seed_ptr,
                                       GM_ADDR offset_ptr,
                                       uint32_t offset_intragraph,
                                       LocalTensor<uint8_t>& ub,
                                       uint32_t k[5]) {
  uint64_t seed = seed_ptr != nullptr ? load_u64_gm(seed_ptr, 0, ub) : seed_val;
  uint64_t offset = offset_ptr != nullptr
                        ? (load_u64_gm(offset_ptr, 0, ub) +
                           static_cast<uint64_t>(offset_intragraph))
                        : offset_val;
  k[0] = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
  k[1] = static_cast<uint32_t>(seed >> 32);
  k[2] = static_cast<uint32_t>(offset & 0xFFFFFFFFull);
  k[3] = static_cast<uint32_t>(offset >> 32);
  k[4] = kThreefryParity ^ k[0] ^ k[1] ^ k[2] ^ k[3];
}

__aicore__ inline uint32_t rotl32_scalar(uint32_t x, uint32_t r) {
  return (x << r) | (x >> (32u - r));
}

__aicore__ inline uint32_t threefry4x32_12_scalar(const uint32_t k[5],
                                                  uint32_t c0,
                                                  uint32_t c1,
                                                  uint32_t c2,
                                                  uint32_t c3) {
  uint32_t x0 = c0 + k[0];
  uint32_t x1 = c1 + k[1];
  uint32_t x2 = c2 + k[2];
  uint32_t x3 = c3 + k[3];

  // Rounds 0..3
  x0 += x1;
  x1 = rotl32_scalar(x1, 10u) ^ x0;
  x2 += x3;
  x3 = rotl32_scalar(x3, 26u) ^ x2;
  x0 += x3;
  x3 = rotl32_scalar(x3, 11u) ^ x0;
  x2 += x1;
  x1 = rotl32_scalar(x1, 21u) ^ x2;
  x0 += x1;
  x1 = rotl32_scalar(x1, 13u) ^ x0;
  x2 += x3;
  x3 = rotl32_scalar(x3, 27u) ^ x2;
  x0 += x3;
  x3 = rotl32_scalar(x3, 23u) ^ x0;
  x2 += x1;
  x1 = rotl32_scalar(x1, 5u) ^ x2;
  x0 += k[1];
  x1 += k[2];
  x2 += k[3];
  x3 += k[4] + 1u;

  // Rounds 4..7
  x0 += x1;
  x1 = rotl32_scalar(x1, 6u) ^ x0;
  x2 += x3;
  x3 = rotl32_scalar(x3, 20u) ^ x2;
  x0 += x3;
  x3 = rotl32_scalar(x3, 17u) ^ x0;
  x2 += x1;
  x1 = rotl32_scalar(x1, 11u) ^ x2;
  x0 += x1;
  x1 = rotl32_scalar(x1, 25u) ^ x0;
  x2 += x3;
  x3 = rotl32_scalar(x3, 10u) ^ x2;
  x0 += x3;
  x3 = rotl32_scalar(x3, 18u) ^ x0;
  x2 += x1;
  x1 = rotl32_scalar(x1, 20u) ^ x2;
  x0 += k[2];
  x1 += k[3];
  x2 += k[4];
  x3 += k[0] + 2u;

  // Rounds 8..11
  x0 += x1;
  x1 = rotl32_scalar(x1, 10u) ^ x0;
  x2 += x3;
  x3 = rotl32_scalar(x3, 26u) ^ x2;
  x0 += x3;
  x3 = rotl32_scalar(x3, 11u) ^ x0;
  x2 += x1;
  x1 = rotl32_scalar(x1, 21u) ^ x2;
  x0 += x1;
  x1 = rotl32_scalar(x1, 13u) ^ x0;
  x2 += x3;
  x3 = rotl32_scalar(x3, 27u) ^ x2;
  x0 += x3;
  x3 = rotl32_scalar(x3, 23u) ^ x0;
  x2 += x1;
  x1 = rotl32_scalar(x1, 5u) ^ x2;
  x0 += k[3];
  return x0;
}

__aicore__ inline void xor_u32_vec(LocalTensor<uint32_t>& dst,
                                   const LocalTensor<uint32_t>& a,
                                   const LocalTensor<uint32_t>& b,
                                   LocalTensor<uint32_t>& t1,
                                   LocalTensor<uint32_t>& t2,
                                   int32_t count) {
  auto d16 = dst.ReinterpretCast<uint16_t>();
  auto a16 = a.ReinterpretCast<uint16_t>();
  auto b16 = b.ReinterpretCast<uint16_t>();
  auto t1_16 = t1.ReinterpretCast<uint16_t>();
  auto t2_16 = t2.ReinterpretCast<uint16_t>();
  const int32_t c16 = count * 2;
  Or(t1_16, a16, b16, c16);
  And(t2_16, a16, b16, c16);
  PipeBarrier<PIPE_V>();
  Not(t2_16, t2_16, c16);
  PipeBarrier<PIPE_V>();
  And(d16, t1_16, t2_16, c16);
  PipeBarrier<PIPE_V>();
}

__aicore__ inline void threefry_mix_vec(LocalTensor<uint32_t>& a,
                                        LocalTensor<uint32_t>& b,
                                        LocalTensor<uint32_t>& t1,
                                        LocalTensor<uint32_t>& t2,
                                        uint32_t rot,
                                        int32_t count) {
  auto a_i = a.ReinterpretCast<int32_t>();
  auto b_i = b.ReinterpretCast<int32_t>();
  Add(a_i, a_i, b_i, count);
  ShiftLeft(t1, b, rot, count);
  ShiftRight(t2, b, 32u - rot, count);
  PipeBarrier<PIPE_V>();
  auto b16 = b.ReinterpretCast<uint16_t>();
  auto t1_16 = t1.ReinterpretCast<uint16_t>();
  auto t2_16 = t2.ReinterpretCast<uint16_t>();
  Or(b16, t1_16, t2_16, count * 2);
  PipeBarrier<PIPE_V>();
  xor_u32_vec(b, b, a, t1, t2, count);
}

__aicore__ inline void add_scalar_u32_vec(LocalTensor<uint32_t>& x,
                                          uint32_t val,
                                          int32_t count) {
  auto x_i = x.ReinterpretCast<int32_t>();
  Adds(x_i, x_i, static_cast<int32_t>(val), count);
}

// One vectorized step of SFC32 (Small Fast Chaotic PRNG, 128-bit state:
// 96-bit chaotic state (a, b, c) + 32-bit Weyl counter, passes BigCrush &
// PractRand). Generates `count` uniform uint32 values in 6 vector barriers.
__aicore__ inline void sfc32_step_vec(LocalTensor<uint32_t>& out,
                                      LocalTensor<uint32_t>& a,
                                      LocalTensor<uint32_t>& b,
                                      LocalTensor<uint32_t>& c,
                                      uint32_t& counter,
                                      LocalTensor<uint32_t>& t1,
                                      LocalTensor<uint32_t>& t2,
                                      LocalTensor<uint32_t>& t3,
                                      int32_t count) {
  auto out_i = out.ReinterpretCast<int32_t>();
  auto a_i = a.ReinterpretCast<int32_t>();
  auto b_i = b.ReinterpretCast<int32_t>();
  auto c_i = c.ReinterpretCast<int32_t>();
  auto t2_i = t2.ReinterpretCast<int32_t>();

  auto a16 = a.ReinterpretCast<uint16_t>();
  auto b16 = b.ReinterpretCast<uint16_t>();
  auto c16 = c.ReinterpretCast<uint16_t>();
  auto t1_16 = t1.ReinterpretCast<uint16_t>();
  auto t3_16 = t3.ReinterpretCast<uint16_t>();
  const int32_t c16_len = count * 2;

  // Group 1: W={out, t1, t2}, R={a, b, c}
  Add(out_i, a_i, b_i, count);
  ShiftRight(t1, b, 9u, count);
  ShiftLeft(t2, c, 3u, count);
  PipeBarrier<PIPE_V>();

  // Group 2: W={out, a, t3}, R={out, b, t1}
  Adds(out_i, out_i, static_cast<int32_t>(counter), count);
  Or(a16, b16, t1_16, c16_len);
  And(t3_16, b16, t1_16, c16_len);
  PipeBarrier<PIPE_V>();

  // Group 3: W={t3, b, t1}, R={t3, c, t2}
  Not(t3_16, t3_16, c16_len);
  Add(b_i, c_i, t2_i, count);
  ShiftLeft(t1, c, 21u, count);
  PipeBarrier<PIPE_V>();

  // Group 4: W={a, c}, R={a, t3, c}
  And(a16, a16, t3_16, c16_len);
  ShiftRight(c, c, 11u, count);
  PipeBarrier<PIPE_V>();

  // Group 5: c = rotl32(c, 21)
  Or(c16, c16, t1_16, c16_len);
  PipeBarrier<PIPE_V>();

  // Group 6: c += out
  Add(c_i, c_i, out_i, count);
  PipeBarrier<PIPE_V>();

  counter += 1u;
}

// Seed `kSfcLanes` independent SFC32 streams once per (row, split) task using
// 12-round cryptographic Threefry4x32-12, followed by 2 warmup SFC32 steps.
__aicore__ inline void seed_sfc32_from_threefry(
    LocalTensor<uint32_t>& sfc_a,
    LocalTensor<uint32_t>& sfc_b,
    LocalTensor<uint32_t>& sfc_c,
    uint32_t& sfc_counter,
    const LocalTensor<int32_t>& idx_lanes,
    LocalTensor<uint32_t>& t1,
    LocalTensor<uint32_t>& t2,
    LocalTensor<uint32_t>& t3,
    LocalTensor<uint32_t>& scratch_out,
    const uint32_t k[5],
    int64_t row_id,
    int32_t split_id,
    uint32_t phase_id) {
  const uint32_t c1_val =
      static_cast<uint32_t>(static_cast<uint64_t>(row_id) & 0xFFFFFFFFull);
  const uint32_t c2_val =
      static_cast<uint32_t>(static_cast<uint64_t>(row_id) >> 32) ^
      (phase_id << 24);
  const uint32_t c3_val = static_cast<uint32_t>(split_id);

  Adds(sfc_a.ReinterpretCast<int32_t>(),
       idx_lanes,
       static_cast<int32_t>(k[0]),
       kSfcLanes);
  Duplicate(sfc_b, c1_val + k[1], kSfcLanes);
  Duplicate(sfc_c, c2_val + k[2], kSfcLanes);
  Duplicate(t3, c3_val + k[3], kSfcLanes);
  PipeBarrier<PIPE_V>();

  // Rounds 0..3
  threefry_mix_vec(sfc_a, sfc_b, t1, t2, 10u, kSfcLanes);
  threefry_mix_vec(sfc_c, t3, t1, t2, 26u, kSfcLanes);
  threefry_mix_vec(sfc_a, t3, t1, t2, 11u, kSfcLanes);
  threefry_mix_vec(sfc_c, sfc_b, t1, t2, 21u, kSfcLanes);
  threefry_mix_vec(sfc_a, sfc_b, t1, t2, 13u, kSfcLanes);
  threefry_mix_vec(sfc_c, t3, t1, t2, 27u, kSfcLanes);
  threefry_mix_vec(sfc_a, t3, t1, t2, 23u, kSfcLanes);
  threefry_mix_vec(sfc_c, sfc_b, t1, t2, 5u, kSfcLanes);
  add_scalar_u32_vec(sfc_a, k[1], kSfcLanes);
  add_scalar_u32_vec(sfc_b, k[2], kSfcLanes);
  add_scalar_u32_vec(sfc_c, k[3], kSfcLanes);
  add_scalar_u32_vec(t3, k[4] + 1u, kSfcLanes);
  PipeBarrier<PIPE_V>();

  // Rounds 4..7
  threefry_mix_vec(sfc_a, sfc_b, t1, t2, 6u, kSfcLanes);
  threefry_mix_vec(sfc_c, t3, t1, t2, 20u, kSfcLanes);
  threefry_mix_vec(sfc_a, t3, t1, t2, 17u, kSfcLanes);
  threefry_mix_vec(sfc_c, sfc_b, t1, t2, 11u, kSfcLanes);
  threefry_mix_vec(sfc_a, sfc_b, t1, t2, 25u, kSfcLanes);
  threefry_mix_vec(sfc_c, t3, t1, t2, 10u, kSfcLanes);
  threefry_mix_vec(sfc_a, t3, t1, t2, 18u, kSfcLanes);
  threefry_mix_vec(sfc_c, sfc_b, t1, t2, 20u, kSfcLanes);
  add_scalar_u32_vec(sfc_a, k[2], kSfcLanes);
  add_scalar_u32_vec(sfc_b, k[3], kSfcLanes);
  add_scalar_u32_vec(sfc_c, k[4], kSfcLanes);
  add_scalar_u32_vec(t3, k[0] + 2u, kSfcLanes);
  PipeBarrier<PIPE_V>();

  // Rounds 8..11
  threefry_mix_vec(sfc_a, sfc_b, t1, t2, 10u, kSfcLanes);
  threefry_mix_vec(sfc_c, t3, t1, t2, 26u, kSfcLanes);
  threefry_mix_vec(sfc_a, t3, t1, t2, 11u, kSfcLanes);
  threefry_mix_vec(sfc_c, sfc_b, t1, t2, 21u, kSfcLanes);
  threefry_mix_vec(sfc_a, sfc_b, t1, t2, 13u, kSfcLanes);
  threefry_mix_vec(sfc_c, t3, t1, t2, 27u, kSfcLanes);
  threefry_mix_vec(sfc_a, t3, t1, t2, 23u, kSfcLanes);
  threefry_mix_vec(sfc_c, sfc_b, t1, t2, 5u, kSfcLanes);
  add_scalar_u32_vec(sfc_a, k[3], kSfcLanes);
  add_scalar_u32_vec(sfc_b, k[4], kSfcLanes);
  add_scalar_u32_vec(sfc_c, k[0], kSfcLanes);
  PipeBarrier<PIPE_V>();

  sfc_counter = 1u;
  sfc32_step_vec(
      scratch_out, sfc_a, sfc_b, sfc_c, sfc_counter, t1, t2, t3, kSfcLanes);
  sfc32_step_vec(
      scratch_out, sfc_a, sfc_b, sfc_c, sfc_counter, t1, t2, t3, kSfcLanes);
}

__aicore__ inline void fill_rand_u32_tile(LocalTensor<uint32_t>& dst_u32,
                                          LocalTensor<uint32_t>& sfc_a,
                                          LocalTensor<uint32_t>& sfc_b,
                                          LocalTensor<uint32_t>& sfc_c,
                                          uint32_t& sfc_counter,
                                          LocalTensor<uint32_t>& t1,
                                          LocalTensor<uint32_t>& t2,
                                          LocalTensor<uint32_t>& t3,
                                          int32_t padded_cnt) {
  for (int32_t off = 0; off < padded_cnt; off += kSfcLanes) {
    auto slice = dst_u32[off];
    sfc32_step_vec(
        slice, sfc_a, sfc_b, sfc_c, sfc_counter, t1, t2, t3, kSfcLanes);
  }
}

// Compute negative Gumbel(0, 1) noise: neg_gumbel = ln(Exp(1)) = -Gumbel(0, 1).
// Callers subtract neg_gumbel from logits: logits - neg_gumbel == logits + G.
// Preserves full 24-bit precision down to v = 2^-32 so large vocabularies
// (V = 248K+) have zero FP32 right-tail quantization bias.
// Safe for `neg_gumbel` to alias `r_u32` (r_u32 is dead after initial Cast).
__aicore__ inline void u32_to_neg_gumbel_vec(LocalTensor<float>& neg_gumbel,
                                             LocalTensor<uint32_t>& r_u32,
                                             LocalTensor<float>& tmp1,
                                             LocalTensor<float>& tmp2,
                                             LocalTensor<uint8_t>& mask,
                                             int32_t padded_cnt) {
  ShiftRight(r_u32, r_u32, 1u, padded_cnt);
  PipeBarrier<PIPE_V>();
  Cast(
      tmp1, r_u32.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, padded_cnt);
  PipeBarrier<PIPE_V>();
  Adds(tmp1, tmp1, 0.5f, padded_cnt);
  PipeBarrier<PIPE_V>();
  Muls(tmp1, tmp1, kInv2Pow31, padded_cnt);  // v in [2^-32, 1 - 2^-32]
  PipeBarrier<PIPE_V>();

  // Interleave small branch (tmp2: degree-4 Horner for -ln(1 - v)) and
  // large branch (neg_gumbel: -ln(max(1 - v, 2^-24))) to halve barriers.
  Muls(tmp2, tmp1, 0.25f, padded_cnt);
  Muls(neg_gumbel, tmp1, -1.0f, padded_cnt);
  PipeBarrier<PIPE_V>();

  Adds(tmp2, tmp2, 0.333333343f, padded_cnt);
  Adds(neg_gumbel, neg_gumbel, 1.0f, padded_cnt);
  PipeBarrier<PIPE_V>();

  Mul(tmp2, tmp2, tmp1, padded_cnt);
  Maxs(neg_gumbel, neg_gumbel, kInv2Pow24, padded_cnt);
  PipeBarrier<PIPE_V>();

  Adds(tmp2, tmp2, 0.5f, padded_cnt);
  Ln(neg_gumbel, neg_gumbel, padded_cnt);
  PipeBarrier<PIPE_V>();

  Mul(tmp2, tmp2, tmp1, padded_cnt);
  Muls(neg_gumbel, neg_gumbel, -1.0f, padded_cnt);
  PipeBarrier<PIPE_V>();

  Adds(tmp2, tmp2, 1.0f, padded_cnt);
  CompareScalar(mask, tmp1, 0.0625f, CMPMODE::LT, padded_cnt);
  PipeBarrier<PIPE_V>();

  Mul(tmp2, tmp2, tmp1, padded_cnt);
  PipeBarrier<PIPE_V>();

  Select(neg_gumbel,
         mask,
         tmp2,
         neg_gumbel,
         SELMODE::VSEL_TENSOR_TENSOR_MODE,
         padded_cnt);
  PipeBarrier<PIPE_V>();

  // neg_gumbel = ln(max(e, FLT_MIN)) = -Gumbel(0, 1)
  Maxs(neg_gumbel, neg_gumbel, kFltMin, padded_cnt);
  PipeBarrier<PIPE_V>();
  Ln(neg_gumbel, neg_gumbel, padded_cnt);
  PipeBarrier<PIPE_V>();
}

// Asynchronous MTE2 tile prefetch into ping-pong raw buffer `raw_slot`.
// `evt_base` is 0 for stream A (EVENT_ID0/1) or 2 for stream B (EVENT_ID2/3).
__aicore__ inline void issue_raw_tile(LocalTensor<uint8_t>& raw_slot,
                                      GM_ADDR gm_addr,
                                      uint64_t elem_offset,
                                      int32_t cnt,
                                      int32_t dtype,
                                      int32_t evt_id) {
  const uint64_t elem_bytes = (dtype == 0) ? 4ull : 2ull;
  const uint32_t bytes =
      static_cast<uint32_t>(cnt) * static_cast<uint32_t>(elem_bytes);
  GlobalTensor<uint8_t> gm;
  gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gm_addr) +
                     elem_offset * elem_bytes);
  DataCopyPad(raw_slot,
              gm,
              DataCopyExtParams{1, bytes, 0, 0, 0},
              DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
  if (evt_id == 0) {
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  } else if (evt_id == 1) {
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
  } else if (evt_id == 2) {
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
  } else {
    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
  }
}

__aicore__ inline void wait_mte2_v(int32_t evt_id) {
  if (evt_id == 0) {
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  } else if (evt_id == 1) {
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
  } else if (evt_id == 2) {
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
  } else {
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
  }
}

__aicore__ inline void release_v_mte2(int32_t evt_id) {
  if (evt_id == 0) {
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  } else if (evt_id == 1) {
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
  } else if (evt_id == 2) {
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
  } else {
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
  }
}

// Convert prefetched `raw_slot` into `dst_f32` (after MTE2_V wait).
__aicore__ inline void convert_raw_to_f32(LocalTensor<float>& dst_f32,
                                          LocalTensor<uint8_t>& raw_slot,
                                          int32_t padded_cnt,
                                          int32_t dtype) {
  if (dtype == 0) {
    Adds(dst_f32, raw_slot.ReinterpretCast<float>(), 0.0f, padded_cnt);
  } else if (dtype == 1) {
    Cast(dst_f32,
         raw_slot.ReinterpretCast<half>(),
         RoundMode::CAST_NONE,
         padded_cnt);
  } else {
    Cast(dst_f32,
         raw_slot.ReinterpretCast<bfloat16_t>(),
         RoundMode::CAST_NONE,
         padded_cnt);
  }
}

// Sanitize NaN -> -INFINITY and mask unaligned tail [cnt..padded_cnt-1] ->
// -inf.
__aicore__ inline void sanitize_tile_f32(LocalTensor<float>& dst_f32,
                                         LocalTensor<uint8_t>& mask_buf,
                                         int32_t cnt,
                                         int32_t padded_cnt) {
  PipeBarrier<PIPE_V>();
  Compare(mask_buf, dst_f32, dst_f32, CMPMODE::EQ, padded_cnt);
  PipeBarrier<PIPE_V>();
  Select(dst_f32,
         mask_buf,
         dst_f32,
         neg_inf(),
         SELMODE::VSEL_TENSOR_SCALAR_MODE,
         padded_cnt);
  PipeBarrier<PIPE_V>();

  if (cnt < padded_cnt) {
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const float ninf_val = neg_inf();
    for (int32_t i = cnt; i < padded_cnt; ++i) {
      dst_f32.SetValue(static_cast<uint32_t>(i), ninf_val);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
  }
}

__aicore__ inline void update_argmax_from_tile(LocalTensor<float>& scores,
                                               LocalTensor<float>& work,
                                               LocalTensor<float>& res,
                                               int32_t padded_cnt,
                                               int64_t tile_begin,
                                               float& best_score,
                                               int64_t& best_token) {
  ReduceMax<float>(res, scores, work, padded_cnt, true);
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  float tv = res.GetValue(0);
  uint32_t ti = res.ReinterpretCast<uint32_t>().GetValue(1);
  if (tv == neg_inf()) {
    ti = 0u;
  }
  const int64_t tok = tile_begin + static_cast<int64_t>(ti);
  if (tv > best_score || (tv == best_score && tok < best_token)) {
    best_score = tv;
    best_token = tok;
  }
  SetFlag<HardEvent::S_V>(EVENT_ID0);
  WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

// Compute log(max(p - q, 0)) = log_p + log1mexp(log_q - log_p) in UB.
// Inputs: log_p, log_q (padded_cnt floats). Output written to dst.
// Note: log_q is overwritten as scratch after computing diff,
// so dst may safely alias log_p.
__aicore__ inline void compute_log_residual_vec(LocalTensor<float>& dst,
                                                const LocalTensor<float>& log_p,
                                                LocalTensor<float>& log_q,
                                                LocalTensor<float>& diff,
                                                LocalTensor<float>& tmp,
                                                LocalTensor<uint8_t>& m_valid,
                                                LocalTensor<uint8_t>& m_branch,
                                                int32_t padded_cnt) {
  Sub(diff, log_q, log_p, padded_cnt);
  PipeBarrier<PIPE_V>();

  // Valid iff diff < 0.0f AND log_p > -inf.
  CompareScalar(m_valid, diff, 0.0f, CMPMODE::LT, padded_cnt);
  CompareScalar(m_branch, log_p, neg_inf(), CMPMODE::GT, padded_cnt);
  PipeBarrier<PIPE_V>();
  const int32_t mask_u16 = padded_cnt / 16;
  And(m_valid.ReinterpretCast<uint16_t>(),
      m_valid.ReinterpretCast<uint16_t>(),
      m_branch.ReinterpretCast<uint16_t>(),
      mask_u16);
  // Simultaneously compute branch mask on unmodified diff and start lo/hi
  // clamp.
  CompareScalar(m_branch, diff, kNegLog2, CMPMODE::LT, padded_cnt);
  Mins(log_q, diff, kNegLog2, padded_cnt);
  Mins(tmp, diff, -kFltMin, padded_cnt);
  PipeBarrier<PIPE_V>();

  // Interleave lo branch (log_q) and hi branch (diff = d_hi, tmp = Horner).
  Exp(log_q, log_q, padded_cnt);
  Maxs(diff, tmp, -1.0f, padded_cnt);  // diff = d_hi in [-1, -FLT_MIN]
  PipeBarrier<PIPE_V>();

  Muls(log_q, log_q, -1.0f, padded_cnt);
  Muls(tmp, diff, 1.0f / 720.0f, padded_cnt);
  PipeBarrier<PIPE_V>();

  Adds(log_q, log_q, 1.0f, padded_cnt);
  Adds(tmp, tmp, 1.0f / 120.0f, padded_cnt);
  PipeBarrier<PIPE_V>();

  Maxs(log_q, log_q, kFltMin, padded_cnt);
  Mul(tmp, tmp, diff, padded_cnt);
  PipeBarrier<PIPE_V>();

  Ln(log_q, log_q, padded_cnt);
  Adds(tmp, tmp, 1.0f / 24.0f, padded_cnt);
  PipeBarrier<PIPE_V>();

  Mul(tmp, tmp, diff, padded_cnt);
  PipeBarrier<PIPE_V>();
  Adds(tmp, tmp, 1.0f / 6.0f, padded_cnt);
  PipeBarrier<PIPE_V>();
  Mul(tmp, tmp, diff, padded_cnt);
  PipeBarrier<PIPE_V>();
  Adds(tmp, tmp, 0.5f, padded_cnt);
  PipeBarrier<PIPE_V>();
  Mul(tmp, tmp, diff, padded_cnt);
  PipeBarrier<PIPE_V>();
  Adds(tmp, tmp, 1.0f, padded_cnt);
  PipeBarrier<PIPE_V>();
  Mul(tmp, tmp, diff, padded_cnt);
  PipeBarrier<PIPE_V>();
  Muls(tmp, tmp, -1.0f, padded_cnt);
  PipeBarrier<PIPE_V>();
  Maxs(tmp, tmp, kFltMin, padded_cnt);
  PipeBarrier<PIPE_V>();
  Ln(tmp, tmp, padded_cnt);
  PipeBarrier<PIPE_V>();

  // Select lo (log_q) vs hi (tmp) into log_q, preserving log_p.
  Select(log_q,
         m_branch,
         log_q,
         tmp,
         SELMODE::VSEL_TENSOR_TENSOR_MODE,
         padded_cnt);
  PipeBarrier<PIPE_V>();

  // log_residual = log_p + log1mexp
  Add(dst, log_p, log_q, padded_cnt);
  PipeBarrier<PIPE_V>();

  // Mask invalid positions to -INFINITY.
  Select(dst,
         m_valid,
         dst,
         neg_inf(),
         SELMODE::VSEL_TENSOR_SCALAR_MODE,
         padded_cnt);
  PipeBarrier<PIPE_V>();
}

// Partition [0, vocab) across `num_splits` with 64-element aligned boundaries
// so every non-final split has aligned GM offsets and exact multiple-of-64
// tiles.
__aicore__ inline void compute_split_range(int64_t vocab,
                                           int32_t num_splits,
                                           int32_t split,
                                           int64_t& begin,
                                           int64_t& end) {
  if (num_splits <= 1) {
    begin = 0;
    end = vocab;
    return;
  }
  const int64_t chunks = (vocab + kVecAlign - 1) / kVecAlign;
  const int64_t chunk_per_split = (chunks + num_splits - 1) / num_splits;
  begin = chunk_per_split * split * kVecAlign;
  if (begin > vocab) {
    begin = vocab;
  }
  end = begin + chunk_per_split * kVecAlign;
  if (end > vocab) {
    end = vocab;
  }
}

__aicore__ inline int64_t merge_greedy_splits(GM_ADDR stats,
                                              GM_ADDR tile_tokens,
                                              int64_t row,
                                              int64_t vocab,
                                              int32_t num_splits,
                                              LocalTensor<uint8_t>& stats_ub,
                                              LocalTensor<uint8_t>& tok_ub) {
  if (num_splits <= kMaxBatchSplits) {
    const uint64_t base_idx = static_cast<uint64_t>(row) * num_splits;
    copy_gm_to_ub_bytes(stats_ub,
                        stats,
                        base_idx * 2 * sizeof(float),
                        static_cast<uint32_t>(num_splits) * 2 * sizeof(float));
    copy_gm_to_ub_bytes(tok_ub,
                        tile_tokens,
                        base_idx * sizeof(int64_t),
                        static_cast<uint32_t>(num_splits) * sizeof(int64_t));
    auto sf = stats_ub.ReinterpretCast<float>();
    auto ti = tok_ub.ReinterpretCast<int64_t>();
    float best_v = neg_inf();
    int64_t best_t = vocab;
    for (int32_t s = 0; s < num_splits; ++s) {
      const float v = sf.GetValue(static_cast<uint32_t>(2 * s));
      const int64_t t = ti.GetValue(static_cast<uint32_t>(s));
      if (t >= vocab) {
        continue;
      }
      if (v > best_v || (v == best_v && t < best_t)) {
        best_v = v;
        best_t = t;
      }
    }
    return best_t >= vocab ? 0 : best_t;
  }
  float best_v = neg_inf();
  int64_t best_t = vocab;
  for (int32_t s = 0; s < num_splits; ++s) {
    const uint64_t idx = static_cast<uint64_t>(row * num_splits + s);
    const float v = load_f32_gm(stats, idx * 2, stats_ub);
    const int64_t t = load_i64_gm(tile_tokens, idx, tok_ub);
    if (t >= vocab) {
      continue;
    }
    if (v > best_v || (v == best_v && t < best_t)) {
      best_v = v;
      best_t = t;
    }
  }
  return best_t >= vocab ? 0 : best_t;
}

__aicore__ inline float merge_lse_splits(GM_ADDR stats,
                                         int64_t row,
                                         int32_t num_splits,
                                         LocalTensor<uint8_t>& stats_ub,
                                         LocalTensor<float>& sbuf) {
  float m = neg_inf();
  float sum = 0.0f;
  if (num_splits <= kMaxBatchSplits) {
    const uint64_t base_idx = static_cast<uint64_t>(row) * num_splits;
    copy_gm_to_ub_bytes(stats_ub,
                        stats,
                        base_idx * 2 * sizeof(float),
                        static_cast<uint32_t>(num_splits) * 2 * sizeof(float));
    auto sf = stats_ub.ReinterpretCast<float>();
    for (int32_t s = 0; s < num_splits; ++s) {
      const float sm = sf.GetValue(static_cast<uint32_t>(2 * s));
      const float ss = sf.GetValue(static_cast<uint32_t>(2 * s + 1));
      if (sm == neg_inf() || ss <= 0.0f) {
        continue;
      }
      if (m == neg_inf()) {
        m = sm;
        sum = ss;
      } else if (sm > m) {
        sum = sum * scalar_exp_ub(m - sm, sbuf) + ss;
        m = sm;
      } else {
        sum += ss * scalar_exp_ub(sm - m, sbuf);
      }
    }
  } else {
    for (int32_t s = 0; s < num_splits; ++s) {
      const uint64_t idx = static_cast<uint64_t>(row * num_splits + s);
      const float sm = load_f32_gm(stats, idx * 2, stats_ub);
      const float ss = load_f32_gm(stats, idx * 2 + 1, stats_ub);
      if (sm == neg_inf() || ss <= 0.0f) {
        continue;
      }
      if (m == neg_inf()) {
        m = sm;
        sum = ss;
      } else if (sm > m) {
        sum = sum * scalar_exp_ub(m - sm, sbuf) + ss;
        m = sm;
      } else {
        sum += ss * scalar_exp_ub(sm - m, sbuf);
      }
    }
  }
  if (m == neg_inf() || sum <= 0.0f) {
    return neg_inf();
  }
  return m + scalar_ln_ub(sum, sbuf);
}

}  // namespace

// ============================================================================
// Kernel 1: Fused Random / Mixed Gumbel-Max Sampling (Double-Buffered + SFC32)
// ============================================================================
extern "C" __global__ __aicore__ void npu_random_sample_kernel(
    GM_ADDR logits,
    GM_ADDR do_sample,
    int64_t rows,
    int64_t vocab,
    int32_t dtype,
    int32_t num_splits,
    uint64_t seed_val,
    uint64_t offset_val,
    GM_ADDR seed_ptr,
    GM_ADDR offset_ptr,
    uint32_t offset_intragraph,
    GM_ADDR tile_scores,
    GM_ADDR tile_tokens,
    GM_ADDR output) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int64_t bid = static_cast<int64_t>(GetBlockIdx());
  const int64_t nblocks = static_cast<int64_t>(GetBlockNum());
  const int64_t total_tasks = rows * static_cast<int64_t>(num_splits);
  if (bid >= total_tasks) {
    return;
  }

  TPipe pipe;
  TBuf<TPosition::VECCALC> b_raw0, b_raw1, b_x, b_g, b_tmp1, b_tmp2;
  TBuf<TPosition::VECCALC> b_sfca, b_sfcb, b_sfcc, b_t1, b_t2, b_t3, b_idx;
  TBuf<TPosition::VECCALC> b_work, b_mask, b_res, b_scalar;
  pipe.InitBuffer(b_raw0, kRandTileV * sizeof(float));
  pipe.InitBuffer(b_raw1, kRandTileV * sizeof(float));
  pipe.InitBuffer(b_x, kRandTileV * sizeof(float));
  pipe.InitBuffer(b_g, kRandTileV * sizeof(float));  // shared with u32
  pipe.InitBuffer(b_tmp1, kRandTileV * sizeof(float));
  pipe.InitBuffer(b_tmp2, kRandTileV * sizeof(float));
  pipe.InitBuffer(b_sfca, kSfcLanes * sizeof(uint32_t));
  pipe.InitBuffer(b_sfcb, kSfcLanes * sizeof(uint32_t));
  pipe.InitBuffer(b_sfcc, kSfcLanes * sizeof(uint32_t));
  pipe.InitBuffer(b_t1, kSfcLanes * sizeof(uint32_t));
  pipe.InitBuffer(b_t2, kSfcLanes * sizeof(uint32_t));
  pipe.InitBuffer(b_t3, kSfcLanes * sizeof(uint32_t));
  pipe.InitBuffer(b_idx, kSfcLanes * sizeof(int32_t));
  pipe.InitBuffer(b_work, 4096);
  pipe.InitBuffer(b_mask, 1024);
  pipe.InitBuffer(b_res, 64 * sizeof(float));
  pipe.InitBuffer(b_scalar, 256);

  auto raw0 = b_raw0.Get<uint8_t>();
  auto raw1 = b_raw1.Get<uint8_t>();
  auto x = b_x.Get<float>();
  auto neg_g = b_g.Get<float>();
  auto u32 = b_g.Get<uint32_t>();
  auto tmp1 = b_tmp1.Get<float>();
  auto tmp2 = b_tmp2.Get<float>();
  auto sfc_a = b_sfca.Get<uint32_t>();
  auto sfc_b = b_sfcb.Get<uint32_t>();
  auto sfc_c = b_sfcc.Get<uint32_t>();
  auto t1 = b_t1.Get<uint32_t>();
  auto t2 = b_t2.Get<uint32_t>();
  auto t3 = b_t3.Get<uint32_t>();
  auto idx_lanes = b_idx.Get<int32_t>();
  auto work = b_work.Get<float>();
  auto mask = b_mask.Get<uint8_t>();
  auto res = b_res.Get<float>();
  auto scalar_u8 = b_scalar.Get<uint8_t>();

  CreateVecIndex(idx_lanes, 0, kSfcLanes);
  PipeBarrier<PIPE_V>();

  uint32_t keys[5];
  unpack_rng_keys(seed_val,
                  offset_val,
                  seed_ptr,
                  offset_ptr,
                  offset_intragraph,
                  scalar_u8,
                  keys);

  for (int64_t task = bid; task < total_tasks; task += nblocks) {
    const int64_t row = task / num_splits;
    const int32_t split = static_cast<int32_t>(task % num_splits);
    int64_t col_begin = 0;
    int64_t col_end = 0;
    compute_split_range(vocab, num_splits, split, col_begin, col_end);
    if (col_begin >= col_end) {
      if (num_splits > 1) {
        store_f32_gm(
            tile_scores, static_cast<uint64_t>(task), neg_inf(), scalar_u8);
        store_i64_gm(
            tile_tokens, static_cast<uint64_t>(task), vocab, scalar_u8);
      }
      continue;
    }

    const bool random_row =
        (do_sample == nullptr) ||
        (load_u8_gm(do_sample, static_cast<uint64_t>(row), scalar_u8) != 0);
    float best_score = neg_inf();
    int64_t best_token = col_begin;
    const uint64_t row_base = static_cast<uint64_t>(row) * vocab;
    const int64_t ntiles = (col_end - col_begin + kRandTileV - 1) / kRandTileV;

    // Prefetch tiles 0 and 1 BEFORE seeding PRNG so HBM reads overlap with
    // Threefry4x32-12 initialization!
    {
      const int32_t cnt0 = static_cast<int32_t>(
          (kRandTileV < (col_end - col_begin)) ? kRandTileV
                                               : (col_end - col_begin));
      issue_raw_tile(raw0,
                     logits,
                     row_base + static_cast<uint64_t>(col_begin),
                     cnt0,
                     dtype,
                     0);
      if (ntiles > 1) {
        const int64_t col1 = col_begin + kRandTileV;
        const int32_t cnt1 = static_cast<int32_t>(
            (col1 + kRandTileV < col_end) ? kRandTileV : (col_end - col1));
        issue_raw_tile(raw1,
                       logits,
                       row_base + static_cast<uint64_t>(col1),
                       cnt1,
                       dtype,
                       1);
      }
    }

    uint32_t sfc_counter = 1u;
    if (random_row) {
      auto scratch_u32 = tmp1.ReinterpretCast<uint32_t>();
      seed_sfc32_from_threefry(sfc_a,
                               sfc_b,
                               sfc_c,
                               sfc_counter,
                               idx_lanes,
                               t1,
                               t2,
                               t3,
                               scratch_u32,
                               keys,
                               row,
                               split,
                               0u);
    }

    for (int64_t ti = 0; ti < ntiles; ++ti) {
      const int64_t col = col_begin + ti * kRandTileV;
      const int32_t cnt = static_cast<int32_t>(
          (col + kRandTileV < col_end) ? kRandTileV : (col_end - col));
      const int32_t padded = align_up_64(cnt);
      const int32_t slot = static_cast<int32_t>(ti & 1);
      auto& raw_cur = (slot == 0) ? raw0 : raw1;

      wait_mte2_v(slot);
      convert_raw_to_f32(x, raw_cur, padded, dtype);
      if (ti + 2 < ntiles) {
        release_v_mte2(slot);
        const int64_t col_n = col_begin + (ti + 2) * kRandTileV;
        const int32_t cnt_n = static_cast<int32_t>(
            (col_n + kRandTileV < col_end) ? kRandTileV : (col_end - col_n));
        issue_raw_tile(raw_cur,
                       logits,
                       row_base + static_cast<uint64_t>(col_n),
                       cnt_n,
                       dtype,
                       slot);
      }

      sanitize_tile_f32(x, mask, cnt, padded);

      if (random_row) {
        fill_rand_u32_tile(
            u32, sfc_a, sfc_b, sfc_c, sfc_counter, t1, t2, t3, padded);
        u32_to_neg_gumbel_vec(neg_g, u32, tmp1, tmp2, mask, padded);
        Sub(x, x, neg_g, padded);
        PipeBarrier<PIPE_V>();
      }

      update_argmax_from_tile(
          x, work, res, padded, col, best_score, best_token);
    }

    // Drain Vector reads of raw0/raw1 before next task issues MTE2 into them.
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

    if (num_splits == 1) {
      store_i64_gm(output, static_cast<uint64_t>(row), best_token, scalar_u8);
    } else {
      store_f32_gm(
          tile_scores, static_cast<uint64_t>(task), best_score, scalar_u8);
      store_i64_gm(
          tile_tokens, static_cast<uint64_t>(task), best_token, scalar_u8);
    }
  }
}

// ============================================================================
// Kernel 2: Single-Pass Online Row Stats (8192-Tile Double-Buffered)
// ============================================================================
extern "C" __global__ __aicore__ void npu_rejection_stats_kernel(
    GM_ADDR target_logits,
    GM_ADDR draft_logits,
    int64_t target_rows,
    int64_t draft_rows,
    int64_t draft_width,
    int64_t vocab,
    int32_t target_dtype,
    int32_t draft_dtype,
    int32_t num_splits,
    int32_t all_greedy,
    int32_t skip_bonus_rows,
    GM_ADDR stats,
    GM_ADDR tile_tokens) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int64_t bid = static_cast<int64_t>(GetBlockIdx());
  const int64_t nblocks = static_cast<int64_t>(GetBlockNum());
  const int64_t total_rows = target_rows + draft_rows;
  const int64_t total_tasks = total_rows * static_cast<int64_t>(num_splits);
  if (bid >= total_tasks) {
    return;
  }

  TPipe pipe;
  TBuf<TPosition::VECCALC> b_raw0, b_raw1, b_x, b_tmp, b_work, b_mask, b_res,
      b_sbuf, b_scalar;
  pipe.InitBuffer(b_raw0, kStatsTileV * sizeof(float));
  pipe.InitBuffer(b_raw1, kStatsTileV * sizeof(float));
  pipe.InitBuffer(b_x, kStatsTileV * sizeof(float));
  pipe.InitBuffer(b_tmp, kStatsTileV * sizeof(float));
  pipe.InitBuffer(b_work, 8192);
  pipe.InitBuffer(b_mask, 2048);
  pipe.InitBuffer(b_res, 64 * sizeof(float));
  pipe.InitBuffer(b_sbuf, 64 * sizeof(float));
  pipe.InitBuffer(b_scalar, 256);

  auto raw0 = b_raw0.Get<uint8_t>();
  auto raw1 = b_raw1.Get<uint8_t>();
  auto x = b_x.Get<float>();
  auto tmp = b_tmp.Get<float>();
  auto work = b_work.Get<float>();
  auto mask = b_mask.Get<uint8_t>();
  auto res = b_res.Get<float>();
  auto sbuf = b_sbuf.Get<float>();
  auto scalar_u8 = b_scalar.Get<uint8_t>();

  const int64_t width = draft_width + 1;

  for (int64_t task = bid; task < total_tasks; task += nblocks) {
    const int64_t row = task / num_splits;
    const int32_t split = static_cast<int32_t>(task % num_splits);
    int64_t col_begin = 0;
    int64_t col_end = 0;
    compute_split_range(vocab, num_splits, split, col_begin, col_end);
    if (col_begin >= col_end) {
      store_f32_pair_gm(
          stats, static_cast<uint64_t>(task), neg_inf(), 0.0f, scalar_u8);
      store_i64_gm(tile_tokens, static_cast<uint64_t>(task), vocab, scalar_u8);
      continue;
    }

    const bool is_target = (row < target_rows);
    GM_ADDR src_addr = is_target ? target_logits : draft_logits;
    const int32_t dtype = is_target ? target_dtype : draft_dtype;
    int64_t phys_row = 0;
    if (is_target) {
      if (skip_bonus_rows != 0) {
        phys_row = (row / draft_width) * width + (row % draft_width);
      } else {
        phys_row = row;
      }
    } else {
      phys_row = row - target_rows;
    }
    const uint64_t row_base = static_cast<uint64_t>(phys_row) * vocab;
    const int64_t ntiles =
        (col_end - col_begin + kStatsTileV - 1) / kStatsTileV;

    // Prefetch tiles 0 and 1.
    {
      const int32_t cnt0 = static_cast<int32_t>(
          (kStatsTileV < (col_end - col_begin)) ? kStatsTileV
                                                : (col_end - col_begin));
      issue_raw_tile(raw0,
                     src_addr,
                     row_base + static_cast<uint64_t>(col_begin),
                     cnt0,
                     dtype,
                     0);
      if (ntiles > 1) {
        const int64_t col1 = col_begin + kStatsTileV;
        const int32_t cnt1 = static_cast<int32_t>(
            (col1 + kStatsTileV < col_end) ? kStatsTileV : (col_end - col1));
        issue_raw_tile(raw1,
                       src_addr,
                       row_base + static_cast<uint64_t>(col1),
                       cnt1,
                       dtype,
                       1);
      }
    }

    float split_max = neg_inf();
    float split_sum = 0.0f;
    int64_t split_argmax = col_begin;

    for (int64_t ti = 0; ti < ntiles; ++ti) {
      const int64_t col = col_begin + ti * kStatsTileV;
      const int32_t cnt = static_cast<int32_t>(
          (col + kStatsTileV < col_end) ? kStatsTileV : (col_end - col));
      const int32_t padded = align_up_64(cnt);
      const int32_t slot = static_cast<int32_t>(ti & 1);
      auto& raw_cur = (slot == 0) ? raw0 : raw1;

      wait_mte2_v(slot);
      convert_raw_to_f32(x, raw_cur, padded, dtype);
      if (ti + 2 < ntiles) {
        release_v_mte2(slot);
        const int64_t col_n = col_begin + (ti + 2) * kStatsTileV;
        const int32_t cnt_n = static_cast<int32_t>(
            (col_n + kStatsTileV < col_end) ? kStatsTileV : (col_end - col_n));
        issue_raw_tile(raw_cur,
                       src_addr,
                       row_base + static_cast<uint64_t>(col_n),
                       cnt_n,
                       dtype,
                       slot);
      }

      sanitize_tile_f32(x, mask, cnt, padded);

      ReduceMax<float>(res, x, work, padded, true);
      SetFlag<HardEvent::V_S>(EVENT_ID0);
      WaitFlag<HardEvent::V_S>(EVENT_ID0);
      float t_max = res.GetValue(0);
      uint32_t t_idx = res.ReinterpretCast<uint32_t>().GetValue(1);
      if (t_max == neg_inf()) {
        t_idx = 0u;
      }
      const int64_t tok = col + static_cast<int64_t>(t_idx);
      SetFlag<HardEvent::S_V>(EVENT_ID0);
      WaitFlag<HardEvent::S_V>(EVENT_ID0);

      if (all_greedy == 0 && t_max > neg_inf()) {
        Adds(tmp, x, -t_max, padded);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, padded);
        PipeBarrier<PIPE_V>();
        ReduceSum<float>(res, tmp, work, padded);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float t_sum = res.GetValue(0);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        if (split_max == neg_inf()) {
          split_max = t_max;
          split_sum = t_sum;
          split_argmax = tok;
        } else if (t_max > split_max) {
          float scale = scalar_exp_ub(split_max - t_max, sbuf);
          split_sum = split_sum * scale + t_sum;
          split_max = t_max;
          split_argmax = tok;
        } else {
          float scale = scalar_exp_ub(t_max - split_max, sbuf);
          split_sum += t_sum * scale;
          if (t_max == split_max && tok < split_argmax) {
            split_argmax = tok;
          }
        }
      } else {
        if (t_max > split_max || (t_max == split_max && tok < split_argmax)) {
          split_max = t_max;
          split_argmax = tok;
        }
      }
    }

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

    store_f32_pair_gm(
        stats, static_cast<uint64_t>(task), split_max, split_sum, scalar_u8);
    store_i64_gm(
        tile_tokens, static_cast<uint64_t>(task), split_argmax, scalar_u8);
  }
}

// ============================================================================
// Kernel 3: Per-Request Acceptance & Greedy Prefix Commit (Batched GM I/O)
// ============================================================================
extern "C" __global__ __aicore__ void npu_rejection_accept_kernel(
    GM_ADDR target_logits,
    GM_ADDR draft_token_ids,
    GM_ADDR draft_logits,
    GM_ADDR stats,
    GM_ADDR tile_tokens,
    GM_ADDR do_sample,
    int64_t batch,
    int64_t draft_width,
    int64_t stats_target_rows,
    int64_t vocab,
    int32_t target_dtype,
    int32_t draft_dtype,
    int32_t id_dtype,
    int32_t num_splits,
    int32_t all_greedy,
    int32_t skip_bonus_rows,
    uint64_t seed_val,
    uint64_t offset_val,
    GM_ADDR seed_ptr,
    GM_ADDR offset_ptr,
    uint32_t offset_intragraph,
    GM_ADDR positions,
    GM_ADDR normalizers,
    GM_ADDR output) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int64_t bid = static_cast<int64_t>(GetBlockIdx());
  const int64_t nblocks = static_cast<int64_t>(GetBlockNum());
  if (bid >= batch) {
    return;
  }

  TPipe pipe;
  TBuf<TPosition::VECCALC> b_scalar, b_sbuf, b_raw1, b_f1;
  TBuf<TPosition::VECCALC> b_stats_ub, b_tok_ub, b_out_ub, b_id_ub;
  pipe.InitBuffer(b_scalar, 256);
  pipe.InitBuffer(b_sbuf, 64 * sizeof(float));
  pipe.InitBuffer(b_raw1, 64);
  pipe.InitBuffer(b_f1, 64 * sizeof(float));
  pipe.InitBuffer(b_stats_ub, kMaxBatchSplits * 2 * sizeof(float));
  pipe.InitBuffer(b_tok_ub, kMaxBatchSplits * sizeof(int64_t));
  pipe.InitBuffer(b_out_ub, kMaxBatchWidth * sizeof(int64_t));
  pipe.InitBuffer(b_id_ub, kMaxBatchWidth * sizeof(int64_t));

  auto scalar_u8 = b_scalar.Get<uint8_t>();
  auto sbuf = b_sbuf.Get<float>();
  auto raw1 = b_raw1.Get<uint8_t>();
  auto f1 = b_f1.Get<float>();
  auto stats_ub = b_stats_ub.Get<uint8_t>();
  auto tok_ub = b_tok_ub.Get<uint8_t>();
  auto out_ub = b_out_ub.Get<uint8_t>();
  auto id_ub = b_id_ub.Get<uint8_t>();

  uint32_t keys[5];
  if (all_greedy == 0) {
    unpack_rng_keys(seed_val,
                    offset_val,
                    seed_ptr,
                    offset_ptr,
                    offset_intragraph,
                    scalar_u8,
                    keys);
  }

  const int64_t width = draft_width + 1;
  const bool batch_io = (width <= kMaxBatchWidth);

  for (int64_t req = bid; req < batch; req += nblocks) {
    const bool random_req =
        (all_greedy == 0) &&
        ((do_sample == nullptr) ||
         (load_u8_gm(do_sample, static_cast<uint64_t>(req), scalar_u8) != 0));
    const uint64_t out_base = static_cast<uint64_t>(req * width);

    auto out_i64 = out_ub.ReinterpretCast<int64_t>();
    if (batch_io) {
      for (int64_t step = 0; step < width; ++step) {
        out_i64.SetValue(static_cast<uint32_t>(step), -1);
      }
      if (draft_width > 0) {
        const uint32_t id_bytes =
            static_cast<uint32_t>(draft_width) * (id_dtype == 0 ? 4u : 8u);
        copy_gm_to_ub_bytes(id_ub,
                            draft_token_ids,
                            static_cast<uint64_t>(req * draft_width) *
                                (id_dtype == 0 ? 4ull : 8ull),
                            id_bytes);
      }
    } else {
      for (int64_t step = 0; step < width; ++step) {
        store_i64_gm(
            output, out_base + static_cast<uint64_t>(step), -1, scalar_u8);
      }
    }
    store_i64_gm(positions, static_cast<uint64_t>(req), -1, scalar_u8);

    bool rejected = false;
    for (int64_t step = 0; step < draft_width; ++step) {
      const int64_t target_row = req * width + step;
      const int64_t draft_row = req * draft_width + step;
      const int64_t stats_t_row =
          (skip_bonus_rows != 0) ? draft_row : target_row;
      int64_t draft_tok = 0;
      if (batch_io) {
        if (id_dtype == 0) {
          draft_tok =
              static_cast<int64_t>(id_ub.ReinterpretCast<int32_t>().GetValue(
                  static_cast<uint32_t>(step)));
        } else {
          draft_tok = id_ub.ReinterpretCast<int64_t>().GetValue(
              static_cast<uint32_t>(step));
        }
      } else {
        draft_tok = load_token_id_gm(draft_token_ids,
                                     static_cast<uint64_t>(draft_row),
                                     id_dtype,
                                     scalar_u8);
      }
      const bool valid_draft = (draft_tok >= 0 && draft_tok < vocab);

      if (!random_req) {
        const int64_t selected = merge_greedy_splits(stats,
                                                     tile_tokens,
                                                     stats_t_row,
                                                     vocab,
                                                     num_splits,
                                                     stats_ub,
                                                     tok_ub);
        if (batch_io) {
          out_i64.SetValue(static_cast<uint32_t>(step), selected);
        } else {
          store_i64_gm(output,
                       out_base + static_cast<uint64_t>(step),
                       selected,
                       scalar_u8);
        }
        if (selected != draft_tok) {
          rejected = true;
          break;
        }
        continue;
      }

      const float t_lse =
          merge_lse_splits(stats, stats_t_row, num_splits, stats_ub, sbuf);
      const float d_lse = (draft_logits != nullptr)
                              ? merge_lse_splits(stats,
                                                 stats_target_rows + draft_row,
                                                 num_splits,
                                                 stats_ub,
                                                 sbuf)
                              : 0.0f;

      const uint32_t r = threefry4x32_12_scalar(
          keys,
          static_cast<uint32_t>(step),
          static_cast<uint32_t>(static_cast<uint64_t>(req) & 0xFFFFFFFFull),
          static_cast<uint32_t>(static_cast<uint64_t>(req) >> 32) ^ (1u << 24),
          0u);
      const float u =
          (static_cast<float>(static_cast<int32_t>(r >> 1)) + 0.5f) *
          kInv2Pow31;
      const float log_u = scalar_ln_ub(u, sbuf);

      float log_accept = neg_inf();
      if (valid_draft && t_lse > neg_inf() &&
          (draft_logits == nullptr || d_lse > neg_inf())) {
        const float t_val =
            load_scalar_logit_f32(target_logits,
                                  static_cast<uint64_t>(target_row) * vocab +
                                      static_cast<uint64_t>(draft_tok),
                                  target_dtype,
                                  raw1,
                                  f1);
        log_accept = t_val - t_lse;
        if (draft_logits != nullptr) {
          const float d_val =
              load_scalar_logit_f32(draft_logits,
                                    static_cast<uint64_t>(draft_row) * vocab +
                                        static_cast<uint64_t>(draft_tok),
                                    draft_dtype,
                                    raw1,
                                    f1);
          log_accept -= (d_val - d_lse);
        }
      }

      if (valid_draft && log_u < log_accept) {
        if (batch_io) {
          out_i64.SetValue(static_cast<uint32_t>(step), draft_tok);
        } else {
          store_i64_gm(output,
                       out_base + static_cast<uint64_t>(step),
                       draft_tok,
                       scalar_u8);
        }
      } else {
        store_i64_gm(positions, static_cast<uint64_t>(req), step, scalar_u8);
        store_f32_pair_gm(
            normalizers, static_cast<uint64_t>(req), t_lse, d_lse, scalar_u8);
        rejected = true;
        break;
      }
    }

    if (!rejected) {
      if (random_req) {
        store_i64_gm(
            positions, static_cast<uint64_t>(req), draft_width, scalar_u8);
      } else {
        const int64_t bonus_tok = merge_greedy_splits(stats,
                                                      tile_tokens,
                                                      req * width + draft_width,
                                                      vocab,
                                                      num_splits,
                                                      stats_ub,
                                                      tok_ub);
        if (batch_io) {
          out_i64.SetValue(static_cast<uint32_t>(draft_width), bonus_tok);
        } else {
          store_i64_gm(output,
                       out_base + static_cast<uint64_t>(draft_width),
                       bonus_tok,
                       scalar_u8);
        }
      }
    }

    if (batch_io) {
      copy_ub_to_gm_bytes(output,
                          out_base * sizeof(int64_t),
                          out_ub,
                          static_cast<uint32_t>(width) * sizeof(int64_t));
    }
  }
}

// ============================================================================
// Kernel 4: Fused Residual Recovery & Bonus Sampling (Double-Buffered + SFC32)
// ============================================================================
extern "C" __global__ __aicore__ void npu_rejection_recover_kernel(
    GM_ADDR target_logits,
    GM_ADDR draft_token_ids,
    GM_ADDR draft_logits,
    GM_ADDR positions,
    GM_ADDR normalizers,
    int64_t batch,
    int64_t draft_width,
    int64_t vocab,
    int32_t target_dtype,
    int32_t draft_dtype,
    int32_t id_dtype,
    int32_t num_splits,
    uint64_t seed_val,
    uint64_t offset_val,
    GM_ADDR seed_ptr,
    GM_ADDR offset_ptr,
    uint32_t offset_intragraph,
    GM_ADDR tile_scores,
    GM_ADDR tile_tokens,
    GM_ADDR output) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int64_t bid = static_cast<int64_t>(GetBlockIdx());
  const int64_t nblocks = static_cast<int64_t>(GetBlockNum());
  const int64_t total_tasks = batch * static_cast<int64_t>(num_splits);
  if (bid >= total_tasks) {
    return;
  }

  TPipe pipe;
  TBuf<TPosition::VECCALC> b_raw_p0, b_raw_p1, b_raw_q0, b_raw_q1;
  TBuf<TPosition::VECCALC> b_logp, b_logq, b_g, b_tmp1, b_tmp2;
  TBuf<TPosition::VECCALC> b_sfca, b_sfcb, b_sfcc, b_t1, b_t2, b_t3, b_idx;
  TBuf<TPosition::VECCALC> b_work, b_mask1, b_mask2, b_res, b_scalar;
  pipe.InitBuffer(b_raw_p0, kRecTileV * sizeof(float));
  pipe.InitBuffer(b_raw_p1, kRecTileV * sizeof(float));
  pipe.InitBuffer(b_raw_q0, kRecTileV * sizeof(float));
  pipe.InitBuffer(b_raw_q1, kRecTileV * sizeof(float));
  pipe.InitBuffer(b_logp, kRecTileV * sizeof(float));
  pipe.InitBuffer(b_logq, kRecTileV * sizeof(float));
  pipe.InitBuffer(b_g, kRecTileV * sizeof(float));  // shared with u32
  pipe.InitBuffer(b_tmp1, kRecTileV * sizeof(float));
  pipe.InitBuffer(b_tmp2, kRecTileV * sizeof(float));
  pipe.InitBuffer(b_sfca, kSfcLanes * sizeof(uint32_t));
  pipe.InitBuffer(b_sfcb, kSfcLanes * sizeof(uint32_t));
  pipe.InitBuffer(b_sfcc, kSfcLanes * sizeof(uint32_t));
  pipe.InitBuffer(b_t1, kSfcLanes * sizeof(uint32_t));
  pipe.InitBuffer(b_t2, kSfcLanes * sizeof(uint32_t));
  pipe.InitBuffer(b_t3, kSfcLanes * sizeof(uint32_t));
  pipe.InitBuffer(b_idx, kSfcLanes * sizeof(int32_t));
  pipe.InitBuffer(b_work, 4096);
  pipe.InitBuffer(b_mask1, 512);
  pipe.InitBuffer(b_mask2, 512);
  pipe.InitBuffer(b_res, 64 * sizeof(float));
  pipe.InitBuffer(b_scalar, 256);

  auto raw_p0 = b_raw_p0.Get<uint8_t>();
  auto raw_p1 = b_raw_p1.Get<uint8_t>();
  auto raw_q0 = b_raw_q0.Get<uint8_t>();
  auto raw_q1 = b_raw_q1.Get<uint8_t>();
  auto log_p = b_logp.Get<float>();
  auto log_q = b_logq.Get<float>();
  auto neg_g = b_g.Get<float>();
  auto u32 = b_g.Get<uint32_t>();
  auto tmp1 = b_tmp1.Get<float>();
  auto tmp2 = b_tmp2.Get<float>();
  auto sfc_a = b_sfca.Get<uint32_t>();
  auto sfc_b = b_sfcb.Get<uint32_t>();
  auto sfc_c = b_sfcc.Get<uint32_t>();
  auto t1 = b_t1.Get<uint32_t>();
  auto t2 = b_t2.Get<uint32_t>();
  auto t3 = b_t3.Get<uint32_t>();
  auto idx_lanes = b_idx.Get<int32_t>();
  auto work = b_work.Get<float>();
  auto mask1 = b_mask1.Get<uint8_t>();
  auto mask2 = b_mask2.Get<uint8_t>();
  auto res = b_res.Get<float>();
  auto scalar_u8 = b_scalar.Get<uint8_t>();

  CreateVecIndex(idx_lanes, 0, kSfcLanes);
  PipeBarrier<PIPE_V>();

  uint32_t keys[5];
  unpack_rng_keys(seed_val,
                  offset_val,
                  seed_ptr,
                  offset_ptr,
                  offset_intragraph,
                  scalar_u8,
                  keys);

  const int64_t width = draft_width + 1;

  for (int64_t task = bid; task < total_tasks; task += nblocks) {
    const int64_t req = task / num_splits;
    const int32_t split = static_cast<int32_t>(task % num_splits);
    const int64_t pos =
        load_i64_gm(positions, static_cast<uint64_t>(req), scalar_u8);
    if (pos < 0) {
      continue;
    }

    int64_t col_begin = 0;
    int64_t col_end = 0;
    compute_split_range(vocab, num_splits, split, col_begin, col_end);
    if (col_begin >= col_end) {
      if (num_splits > 1) {
        store_f32_gm(
            tile_scores, static_cast<uint64_t>(task), neg_inf(), scalar_u8);
        store_i64_gm(
            tile_tokens, static_cast<uint64_t>(task), vocab, scalar_u8);
      }
      continue;
    }

    const uint64_t t_row_base =
        static_cast<uint64_t>(req * width + pos) * vocab;
    const bool is_bonus = (pos >= draft_width);

    float t_lse = 0.0f;
    float d_lse = 0.0f;
    int64_t d_tok = -1;
    bool valid_d = false;
    uint64_t d_row_base = 0;
    if (!is_bonus) {
      t_lse =
          load_f32_gm(normalizers, static_cast<uint64_t>(req) * 2, scalar_u8);
      d_lse = load_f32_gm(
          normalizers, static_cast<uint64_t>(req) * 2 + 1, scalar_u8);
      const int64_t draft_row = req * draft_width + pos;
      d_tok = load_token_id_gm(draft_token_ids,
                               static_cast<uint64_t>(draft_row),
                               id_dtype,
                               scalar_u8);
      valid_d = (d_tok >= 0 && d_tok < vocab);
      d_row_base = static_cast<uint64_t>(draft_row) * vocab;
    }

    float best_score = neg_inf();
    int64_t best_token = col_begin;

    if (!is_bonus && t_lse == neg_inf()) {
      best_score = neg_inf();
      best_token = col_begin;
    } else {
      const bool use_dense_residual = (!is_bonus && draft_logits != nullptr &&
                                       valid_d && d_lse > neg_inf());
      const bool mask_point_draft =
          (!is_bonus && draft_logits == nullptr && valid_d);
      const int64_t ntiles = (col_end - col_begin + kRecTileV - 1) / kRecTileV;

      // Prefetch tiles 0 and 1 before seeding SFC32 so HBM latency overlaps
      // with Threefry4x32-12 init.
      {
        const int32_t cnt0 = static_cast<int32_t>(
            (kRecTileV < (col_end - col_begin)) ? kRecTileV
                                                : (col_end - col_begin));
        issue_raw_tile(raw_p0,
                       target_logits,
                       t_row_base + static_cast<uint64_t>(col_begin),
                       cnt0,
                       target_dtype,
                       0);
        if (use_dense_residual) {
          issue_raw_tile(raw_q0,
                         draft_logits,
                         d_row_base + static_cast<uint64_t>(col_begin),
                         cnt0,
                         draft_dtype,
                         2);
        }
        if (ntiles > 1) {
          const int64_t col1 = col_begin + kRecTileV;
          const int32_t cnt1 = static_cast<int32_t>(
              (col1 + kRecTileV < col_end) ? kRecTileV : (col_end - col1));
          issue_raw_tile(raw_p1,
                         target_logits,
                         t_row_base + static_cast<uint64_t>(col1),
                         cnt1,
                         target_dtype,
                         1);
          if (use_dense_residual) {
            issue_raw_tile(raw_q1,
                           draft_logits,
                           d_row_base + static_cast<uint64_t>(col1),
                           cnt1,
                           draft_dtype,
                           3);
          }
        }
      }

      uint32_t sfc_counter = 1u;
      auto scratch_u32 = tmp1.ReinterpretCast<uint32_t>();
      seed_sfc32_from_threefry(sfc_a,
                               sfc_b,
                               sfc_c,
                               sfc_counter,
                               idx_lanes,
                               t1,
                               t2,
                               t3,
                               scratch_u32,
                               keys,
                               req,
                               split,
                               2u);

      for (int64_t ti = 0; ti < ntiles; ++ti) {
        const int64_t col = col_begin + ti * kRecTileV;
        const int32_t cnt = static_cast<int32_t>(
            (col + kRecTileV < col_end) ? kRecTileV : (col_end - col));
        const int32_t padded = align_up_64(cnt);
        const int32_t slot = static_cast<int32_t>(ti & 1);
        auto& raw_p_cur = (slot == 0) ? raw_p0 : raw_p1;

        wait_mte2_v(slot);
        convert_raw_to_f32(log_p, raw_p_cur, padded, target_dtype);
        if (ti + 2 < ntiles) {
          release_v_mte2(slot);
          const int64_t col_n = col_begin + (ti + 2) * kRecTileV;
          const int32_t cnt_n = static_cast<int32_t>(
              (col_n + kRecTileV < col_end) ? kRecTileV : (col_end - col_n));
          issue_raw_tile(raw_p_cur,
                         target_logits,
                         t_row_base + static_cast<uint64_t>(col_n),
                         cnt_n,
                         target_dtype,
                         slot);
        }
        sanitize_tile_f32(log_p, mask1, cnt, padded);

        if (use_dense_residual) {
          Adds(log_p, log_p, -t_lse, padded);
          auto& raw_q_cur = (slot == 0) ? raw_q0 : raw_q1;
          const int32_t q_evt = slot + 2;
          wait_mte2_v(q_evt);
          convert_raw_to_f32(log_q, raw_q_cur, padded, draft_dtype);
          if (ti + 2 < ntiles) {
            release_v_mte2(q_evt);
            const int64_t col_n = col_begin + (ti + 2) * kRecTileV;
            const int32_t cnt_n = static_cast<int32_t>(
                (col_n + kRecTileV < col_end) ? kRecTileV : (col_end - col_n));
            issue_raw_tile(raw_q_cur,
                           draft_logits,
                           d_row_base + static_cast<uint64_t>(col_n),
                           cnt_n,
                           draft_dtype,
                           q_evt);
          }
          sanitize_tile_f32(log_q, mask1, cnt, padded);
          Adds(log_q, log_q, -d_lse, padded);
          PipeBarrier<PIPE_V>();
          compute_log_residual_vec(
              log_p, log_p, log_q, tmp1, tmp2, mask1, mask2, padded);
        } else if (mask_point_draft && d_tok >= col && d_tok < col + cnt) {
          SetFlag<HardEvent::V_S>(EVENT_ID0);
          WaitFlag<HardEvent::V_S>(EVENT_ID0);
          log_p.SetValue(static_cast<uint32_t>(d_tok - col), neg_inf());
          SetFlag<HardEvent::S_V>(EVENT_ID0);
          WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }

        fill_rand_u32_tile(
            u32, sfc_a, sfc_b, sfc_c, sfc_counter, t1, t2, t3, padded);
        u32_to_neg_gumbel_vec(neg_g, u32, tmp1, tmp2, mask1, padded);
        Sub(log_p, log_p, neg_g, padded);
        PipeBarrier<PIPE_V>();

        update_argmax_from_tile(
            log_p, work, res, padded, col, best_score, best_token);
      }

      SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
      WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }

    if (num_splits == 1) {
      store_i64_gm(output,
                   static_cast<uint64_t>(req * width + pos),
                   best_token,
                   scalar_u8);
    } else {
      store_f32_gm(
          tile_scores, static_cast<uint64_t>(task), best_score, scalar_u8);
      store_i64_gm(
          tile_tokens, static_cast<uint64_t>(task), best_token, scalar_u8);
    }
  }
}

// ============================================================================
// Kernel 5: Merge Split-V Tile Argmax Results (Batched GM Load)
// ============================================================================
extern "C" __global__ __aicore__ void npu_merge_tiles_kernel(
    GM_ADDR tile_scores,
    GM_ADDR tile_tokens,
    GM_ADDR positions,
    int64_t rows,
    int64_t width,
    int32_t num_splits,
    GM_ADDR output) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int64_t bid = static_cast<int64_t>(GetBlockIdx());
  const int64_t nblocks = static_cast<int64_t>(GetBlockNum());
  if (bid >= rows) {
    return;
  }

  TPipe pipe;
  TBuf<TPosition::VECCALC> b_scalar, b_sc, b_tk;
  pipe.InitBuffer(b_scalar, 256);
  pipe.InitBuffer(b_sc, kMaxBatchSplits * sizeof(float));
  pipe.InitBuffer(b_tk, kMaxBatchSplits * sizeof(int64_t));
  auto scalar_u8 = b_scalar.Get<uint8_t>();
  auto sc_ub = b_sc.Get<uint8_t>();
  auto tk_ub = b_tk.Get<uint8_t>();

  for (int64_t row = bid; row < rows; row += nblocks) {
    int64_t pos = 0;
    if (positions != nullptr) {
      pos = load_i64_gm(positions, static_cast<uint64_t>(row), scalar_u8);
      if (pos < 0) {
        continue;
      }
    }
    float best_score = neg_inf();
    int64_t best_token = 0;
    bool has_any = false;
    if (num_splits <= kMaxBatchSplits) {
      const uint64_t base_idx = static_cast<uint64_t>(row) * num_splits;
      copy_gm_to_ub_bytes(sc_ub,
                          tile_scores,
                          base_idx * sizeof(float),
                          static_cast<uint32_t>(num_splits) * sizeof(float));
      copy_gm_to_ub_bytes(tk_ub,
                          tile_tokens,
                          base_idx * sizeof(int64_t),
                          static_cast<uint32_t>(num_splits) * sizeof(int64_t));
      auto sf = sc_ub.ReinterpretCast<float>();
      auto ti = tk_ub.ReinterpretCast<int64_t>();
      for (int32_t s = 0; s < num_splits; ++s) {
        const float sc = sf.GetValue(static_cast<uint32_t>(s));
        const int64_t tok = ti.GetValue(static_cast<uint32_t>(s));
        if (!has_any || sc > best_score ||
            (sc == best_score && tok < best_token)) {
          best_score = sc;
          best_token = tok;
          has_any = true;
        }
      }
    } else {
      for (int32_t s = 0; s < num_splits; ++s) {
        const uint64_t idx = static_cast<uint64_t>(row * num_splits + s);
        const float sc = load_f32_gm(tile_scores, idx, scalar_u8);
        const int64_t tok = load_i64_gm(tile_tokens, idx, scalar_u8);
        if (!has_any || sc > best_score ||
            (sc == best_score && tok < best_token)) {
          best_score = sc;
          best_token = tok;
          has_any = true;
        }
      }
    }
    store_i64_gm(output,
                 static_cast<uint64_t>(row * width + pos),
                 best_token,
                 scalar_u8);
  }
}

// ============================================================================
// Host Launchers (C++ / ACLRT)
// ============================================================================
namespace xllm::kernel::npu::sampling_detail {

namespace {
inline GM_ADDR as_gm(const void* ptr) {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wignored-attributes"
#endif
  return (GM_ADDR)(const_cast<void*>(ptr));
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
}
}  // namespace

void launch_npu_random_sample(const void* logits,
                              const uint8_t* do_sample,
                              int64_t rows,
                              int64_t vocab,
                              int32_t dtype,
                              int32_t num_splits,
                              int32_t num_blocks,
                              uint64_t seed_val,
                              uint64_t offset_val,
                              const uint64_t* seed_ptr,
                              const uint64_t* offset_ptr,
                              uint32_t offset_intragraph,
                              float* tile_scores,
                              int64_t* tile_tokens,
                              int64_t* output,
                              void* stream) {
  npu_random_sample_kernel<<<num_blocks, nullptr, stream>>>(as_gm(logits),
                                                            as_gm(do_sample),
                                                            rows,
                                                            vocab,
                                                            dtype,
                                                            num_splits,
                                                            seed_val,
                                                            offset_val,
                                                            as_gm(seed_ptr),
                                                            as_gm(offset_ptr),
                                                            offset_intragraph,
                                                            as_gm(tile_scores),
                                                            as_gm(tile_tokens),
                                                            as_gm(output));
}

void launch_npu_rejection_stats(const void* target_logits,
                                const void* draft_logits,
                                int64_t target_rows,
                                int64_t draft_rows,
                                int64_t draft_width,
                                int64_t vocab,
                                int32_t target_dtype,
                                int32_t draft_dtype,
                                int32_t num_splits,
                                int32_t num_blocks,
                                int32_t all_greedy,
                                int32_t skip_bonus_rows,
                                float* stats,
                                int64_t* tile_tokens,
                                void* stream) {
  npu_rejection_stats_kernel<<<num_blocks, nullptr, stream>>>(
      as_gm(target_logits),
      as_gm(draft_logits),
      target_rows,
      draft_rows,
      draft_width,
      vocab,
      target_dtype,
      draft_dtype,
      num_splits,
      all_greedy,
      skip_bonus_rows,
      as_gm(stats),
      as_gm(tile_tokens));
}

void launch_npu_rejection_accept(const void* target_logits,
                                 const void* draft_token_ids,
                                 const void* draft_logits,
                                 const float* stats,
                                 const int64_t* tile_tokens,
                                 const uint8_t* do_sample,
                                 int64_t batch,
                                 int64_t draft_width,
                                 int64_t stats_target_rows,
                                 int64_t vocab,
                                 int32_t target_dtype,
                                 int32_t draft_dtype,
                                 int32_t id_dtype,
                                 int32_t num_splits,
                                 int32_t num_blocks,
                                 int32_t all_greedy,
                                 int32_t skip_bonus_rows,
                                 uint64_t seed_val,
                                 uint64_t offset_val,
                                 const uint64_t* seed_ptr,
                                 const uint64_t* offset_ptr,
                                 uint32_t offset_intragraph,
                                 int64_t* positions,
                                 float* normalizers,
                                 int64_t* output,
                                 void* stream) {
  npu_rejection_accept_kernel<<<num_blocks, nullptr, stream>>>(
      as_gm(target_logits),
      as_gm(draft_token_ids),
      as_gm(draft_logits),
      as_gm(stats),
      as_gm(tile_tokens),
      as_gm(do_sample),
      batch,
      draft_width,
      stats_target_rows,
      vocab,
      target_dtype,
      draft_dtype,
      id_dtype,
      num_splits,
      all_greedy,
      skip_bonus_rows,
      seed_val,
      offset_val,
      as_gm(seed_ptr),
      as_gm(offset_ptr),
      offset_intragraph,
      as_gm(positions),
      as_gm(normalizers),
      as_gm(output));
}

void launch_npu_rejection_recover(const void* target_logits,
                                  const void* draft_token_ids,
                                  const void* draft_logits,
                                  const int64_t* positions,
                                  const float* normalizers,
                                  int64_t batch,
                                  int64_t draft_width,
                                  int64_t vocab,
                                  int32_t target_dtype,
                                  int32_t draft_dtype,
                                  int32_t id_dtype,
                                  int32_t num_splits,
                                  int32_t num_blocks,
                                  uint64_t seed_val,
                                  uint64_t offset_val,
                                  const uint64_t* seed_ptr,
                                  const uint64_t* offset_ptr,
                                  uint32_t offset_intragraph,
                                  float* tile_scores,
                                  int64_t* tile_tokens,
                                  int64_t* output,
                                  void* stream) {
  npu_rejection_recover_kernel<<<num_blocks, nullptr, stream>>>(
      as_gm(target_logits),
      as_gm(draft_token_ids),
      as_gm(draft_logits),
      as_gm(positions),
      as_gm(normalizers),
      batch,
      draft_width,
      vocab,
      target_dtype,
      draft_dtype,
      id_dtype,
      num_splits,
      seed_val,
      offset_val,
      as_gm(seed_ptr),
      as_gm(offset_ptr),
      offset_intragraph,
      as_gm(tile_scores),
      as_gm(tile_tokens),
      as_gm(output));
}

void launch_npu_merge_tiles(const float* tile_scores,
                            const int64_t* tile_tokens,
                            const int64_t* positions,
                            int64_t rows,
                            int64_t width,
                            int32_t num_splits,
                            int32_t num_blocks,
                            int64_t* output,
                            void* stream) {
  npu_merge_tiles_kernel<<<num_blocks, nullptr, stream>>>(as_gm(tile_scores),
                                                          as_gm(tile_tokens),
                                                          as_gm(positions),
                                                          rows,
                                                          width,
                                                          num_splits,
                                                          as_gm(output));
}

}  // namespace xllm::kernel::npu::sampling_detail
