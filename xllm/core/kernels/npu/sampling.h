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

#include <torch/types.h>

#include <cstdint>

namespace xllm {
enum class SamplingMode : int8_t;
}

namespace xllm::kernel::npu {

// Fused NPU Gumbel-Max / greedy sampling from 2-D logits [rows, vocab].
// When `do_sample` is defined (bool [rows]), true rows use Gumbel-Max random
// sampling and false rows use deterministic argmax.
torch::Tensor random_sample(const torch::Tensor& logits,
                            const torch::Tensor& do_sample);

// Fused NPU speculative rejection sampling.
// Target rows [batch * (draft_width + 1), vocab] include the bonus position.
// Missing `draft_logits` means deterministic (point-mass) proposals.
// Invalid/out-of-range draft IDs or empty draft distributions fall back to
// target-only recovery; an entirely masked target keeps lowest-index token 0.
torch::Tensor rejection_sample(const torch::Tensor& target_logits,
                               const torch::Tensor& draft_token_ids,
                               const torch::Tensor& draft_logits,
                               SamplingMode mode,
                               const torch::Tensor& do_sample);

}  // namespace xllm::kernel::npu
