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

#pragma once

#include <glog/logging.h>
#include <torch/types.h>

#include <boost/algorithm/string/predicate.hpp>
#include <string_view>
#include <vector>

#include "core/framework/model/model_args.h"
#include "core/framework/multimodal/mm_data.h"

namespace xllm {

inline torch::ScalarType get_pixel_output_dtype(std::string_view model_dtype) {
  return boost::iequals(model_dtype, "bfloat16") ? torch::kBFloat16
                                                 : torch::kFloat32;
}

class ImageProcessor {
 public:
  virtual ~ImageProcessor() = default;

  virtual bool process(const std::vector<torch::Tensor>& images,
                       std::vector<MMDataItem>& output_items) const = 0;

 protected:
  ImageProcessor() = default;
  explicit ImageProcessor(const ModelArgs& args)
      : output_dtype_(get_pixel_output_dtype(args.dtype())) {}

  torch::ScalarType output_dtype_ = torch::kFloat32;
};

class ImageNoneProcessor final : public ImageProcessor {
 public:
  ImageNoneProcessor() = default;
  explicit ImageNoneProcessor(const ModelArgs&) {}

  bool process(const std::vector<torch::Tensor>& images,
               std::vector<MMDataItem>& output_items) const override {
    LOG(ERROR) << "Image processor is not configured.";
    return false;
  }
};

}  // namespace xllm
