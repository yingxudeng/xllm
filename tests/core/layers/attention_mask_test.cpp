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

#include "core/layers/common/attention_mask.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#if defined(USE_NPU)
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#endif

#include <cstdint>
#include <limits>

namespace xllm::layer {
namespace {

torch::Device test_device() {
#if defined(USE_NPU)
  return torch::Device(torch::kPrivateUse1, 0);
#else
  return torch::Device(torch::kCPU);
#endif
}

TEST(AttentionMaskTest, AppendAndCausalMasksPreserveValues) {
  const torch::Device device = test_device();
  for (const torch::Dtype dtype :
       {torch::kFloat32, torch::kBFloat16, torch::kFloat16}) {
    AttentionMask attention_mask(device, dtype);
    const float mask_value = dtype == torch::kFloat16
                                 ? -std::numeric_limits<float>::infinity()
                                 : -9984.0f;
    for (const int32_t kv_len : {3, 5}) {
      const torch::Tensor actual =
          attention_mask.gen_append_mask(3, kv_len, 7, dtype, device);
      torch::Tensor expected = torch::empty({3, 7}, torch::kFloat32);
      auto values = expected.accessor<float, 2>();
      for (int32_t row = 0; row < 3; ++row) {
        for (int32_t column = 0; column < 7; ++column) {
          values[row][column] = column <= kv_len - 3 + row ? 0.0f : mask_value;
        }
      }
      EXPECT_TRUE(torch::equal(actual.cpu(), expected.to(dtype)));
      EXPECT_EQ(actual.scalar_type(), dtype);
      EXPECT_EQ(actual.device(), device);
      EXPECT_TRUE(actual.is_contiguous());
    }
    const torch::Tensor causal =
        attention_mask.get_attn_mask(160, dtype, device);
    torch::Tensor expected_causal = torch::empty({160, 160}, torch::kFloat32);
    auto cv = expected_causal.accessor<float, 2>();
    for (int32_t r = 0; r < 160; ++r) {
      for (int32_t c = 0; c < 160; ++c) {
        cv[r][c] = c <= r ? 0.0f : mask_value;
      }
    }
    EXPECT_TRUE(torch::equal(causal.cpu(), expected_causal.to(dtype)));
    const torch::Tensor empty =
        attention_mask.gen_append_mask(0, 5, 7, dtype, device);
    EXPECT_EQ(empty.size(0), 0);
    EXPECT_EQ(empty.size(1), 7);
  }
}

#if defined(USE_NPU)
TEST(AttentionMaskTest, AppendMaskPeakMemoryStaysWithinOutputBudget) {
  const torch::Device device(torch::kPrivateUse1, 0);
  AttentionMask attention_mask(device, torch::kBFloat16);
  attention_mask.gen_append_mask(2, 2, 2, torch::kBFloat16, device);
  c10_npu::device_synchronize();
  c10_npu::NPUCachingAllocator::resetPeakStats(0);
  const int64_t initial_bytes = c10_npu::NPUCachingAllocator::getDeviceStats(0)
                                    .allocated_bytes[0]
                                    .current;
  const torch::Tensor mask = attention_mask.gen_append_mask(
      4096, 4096, 4096, torch::kBFloat16, device);
  c10_npu::device_synchronize();
  const int64_t peak_bytes =
      c10_npu::NPUCachingAllocator::getDeviceStats(0).allocated_bytes[0].peak;
  const int64_t output_bytes = mask.numel() * mask.element_size();
  constexpr int64_t kAllocatorMarginBytes = 2 * 1024 * 1024;
  EXPECT_LE(peak_bytes - initial_bytes, output_bytes + kAllocatorMarginBytes);
}
#endif

}  // namespace
}  // namespace xllm::layer
