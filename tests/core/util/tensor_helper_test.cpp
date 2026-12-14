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

#include "core/util/tensor_helper.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <vector>

namespace xllm {
namespace {

TEST(TensorHelperTest, MoveTensorToSameDeviceIsNoOp) {
  auto t = torch::arange(6, torch::kInt32);
  const void* orig_ptr = t.data_ptr();
  std::vector<torch::Tensor> retained;
  move_tensor_to_device_if_needed(t, torch::Device(torch::kCPU), retained);
  EXPECT_EQ(t.data_ptr(), orig_ptr);
  EXPECT_TRUE(retained.empty());
}

TEST(TensorHelperTest, StackTensorsToDeviceHandlesEmptyAndCpuInputs) {
  std::vector<torch::Tensor> retained;
  auto empty =
      stack_tensors_to_device({}, torch::Device(torch::kCPU), retained);
  EXPECT_FALSE(empty.defined());
  EXPECT_TRUE(retained.empty());

  std::vector<torch::Tensor> rows = {
      torch::tensor({1.0f, 2.0f}),
      torch::tensor({3.0f, 4.0f}),
  };
  auto stacked =
      stack_tensors_to_device(rows, torch::Device(torch::kCPU), retained);
  ASSERT_EQ(stacked.sizes(), (torch::IntArrayRef{2, 2}));
  EXPECT_TRUE(
      torch::equal(stacked, torch::tensor({{1.0f, 2.0f}, {3.0f, 4.0f}})));
  EXPECT_TRUE(retained.empty());
}

}  // namespace
}  // namespace xllm
