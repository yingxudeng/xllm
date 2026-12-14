/* Copyright 2025-2026 The xLLM Authors.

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

#include "attention_mask.h"

#include <cstdint>
#include <limits>

namespace xllm {
namespace layer {

AttentionMask::AttentionMask(at::Device device,
                             torch::Dtype dtype,
                             float mask_value) {
  int max_seq_len = 128;
  seq_len_cached_ = max_seq_len;
  if (dtype == torch::kFloat16) {
    mask_value_ = -std::numeric_limits<float>::infinity();
  } else {
    mask_value_ = mask_value;
  }
  const torch::TensorOptions mask_options =
      torch::TensorOptions().dtype(torch::kFloat32).device(device);
  atten_mask_cache_ =
      torch::full({max_seq_len, max_seq_len}, mask_value_, mask_options)
          .triu_(1);
}

torch::Tensor AttentionMask::get_attn_mask(int64_t max_s,
                                           torch::Dtype dtype,
                                           torch::Device device) {
  update_attn_cache(dtype, device, max_s);
  return atten_mask_cache_.slice(0, 0, max_s).slice(1, 0, max_s);
}

torch::Tensor AttentionMask::gen_append_mask(int32_t q_len,
                                             int32_t kv_len,
                                             int32_t max_kv_len,
                                             torch::Dtype dtype,
                                             torch::Device device) {
  const int64_t diagonal = static_cast<int64_t>(kv_len) - q_len + 1;
  const torch::TensorOptions mask_options =
      torch::TensorOptions().dtype(dtype).device(device);
  torch::Tensor mask =
      torch::full({q_len, max_kv_len}, mask_value_, mask_options);
  return mask.triu_(diagonal);
}

void AttentionMask::update_attn_cache(torch::Dtype dtype,
                                      torch::Device device,
                                      int64_t seqlen) {
  if (seqlen > seq_len_cached_ || atten_mask_cache_.dtype() != dtype) {
    seq_len_cached_ = seqlen;
    const torch::TensorOptions mask_options =
        torch::TensorOptions().dtype(dtype).device(device);
    atten_mask_cache_ =
        torch::full({seqlen, seqlen}, mask_value_, mask_options).triu_(1);
  }
}

}  // namespace layer
}  // namespace xllm
