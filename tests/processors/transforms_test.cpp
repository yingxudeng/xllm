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

#include "processors/transforms.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include "processors/image_processor.h"

namespace xllm {
namespace {

TEST(TransformsTest, GetPixelOutputDtypeMatchesModelDtype) {
  EXPECT_EQ(get_pixel_output_dtype("bfloat16"), torch::kBFloat16);
  EXPECT_EQ(get_pixel_output_dtype("BFloat16"), torch::kBFloat16);
  EXPECT_EQ(get_pixel_output_dtype("float16"), torch::kFloat32);
  EXPECT_EQ(get_pixel_output_dtype("float32"), torch::kFloat32);
}

TEST(TransformsTest, NormalizeCastsToRequestedOutputDtype) {
  const auto image =
      torch::tensor({{{0.0f, 127.5f}, {255.0f, 63.75f}}}, torch::kFloat32);
  const auto mean = torch::tensor({127.5f}, torch::kFloat32);
  const auto std = torch::tensor({127.5f}, torch::kFloat32);

  const auto fp32 = transforms::normalize(image, mean, std);
  const auto bf16 = transforms::normalize(image, mean, std, torch::kBFloat16);
  EXPECT_EQ(bf16.scalar_type(), torch::kBFloat16);
  EXPECT_EQ(bf16.nbytes() * 2, fp32.nbytes());
  EXPECT_TRUE(torch::equal(bf16, fp32.to(torch::kBFloat16)));
}

}  // namespace
}  // namespace xllm
