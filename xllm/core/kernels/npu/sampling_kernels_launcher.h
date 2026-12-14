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

#pragma once

#include <cstdint>

namespace xllm::kernel::npu::sampling_detail {

// dtype codes: 0 = FP32, 1 = FP16, 2 = BF16
// id_dtype codes: 0 = INT32, 1 = INT64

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
                              void* stream);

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
                                void* stream);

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
                                 void* stream);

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
                                  void* stream);

void launch_npu_merge_tiles(const float* tile_scores,
                            const int64_t* tile_tokens,
                            const int64_t* positions,
                            int64_t rows,
                            int64_t width,
                            int32_t num_splits,
                            int32_t num_blocks,
                            int64_t* output,
                            void* stream);

}  // namespace xllm::kernel::npu::sampling_detail
