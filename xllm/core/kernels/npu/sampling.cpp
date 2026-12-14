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

#include "core/kernels/npu/sampling.h"

#include <acl/acl.h>
#include <glog/logging.h>
#include <torch/torch.h>
#include <torch_npu/csrc/aten/NPUGeneratorImpl.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <cstdint>
#include <mutex>

#include "core/framework/sampling/sampling_params.h"
#include "core/kernels/npu/sampling_kernels_launcher.h"

namespace xllm::kernel::npu {
namespace {

constexpr int64_t kMinSplitChunk = 4096;
constexpr int64_t kMaxSplits = 64;

int32_t logits_dtype_code(const torch::Tensor& t, const char* name) {
  switch (t.scalar_type()) {
    case torch::kFloat32:
      return 0;
    case torch::kFloat16:
      return 1;
    case torch::kBFloat16:
      return 2;
    default:
      LOG(FATAL) << "NPU sampling " << name
                 << " requires FP32, FP16, or BF16 logits, got "
                 << t.scalar_type();
  }
}

int32_t id_dtype_code(const torch::Tensor& t) {
  switch (t.scalar_type()) {
    case torch::kInt32:
      return 0;
    case torch::kInt64:
      return 1;
    default:
      LOG(FATAL) << "NPU rejection sampling requires int32 or int64 draft IDs, "
                    "got "
                 << t.scalar_type();
  }
}

void check_sampling_logits(const torch::Tensor& logits, const char* name) {
  CHECK(logits.defined() && logits.device().is_privateuseone())
      << name << " must be defined on NPU";
  CHECK_EQ(logits.dim(), 2) << name << " must be 2-D";
  CHECK_GT(logits.size(1), 0) << name << " vocab must be positive";
  (void)logits_dtype_code(logits, name);
}

void check_sampling_mask(const torch::Tensor& mask,
                         int64_t rows,
                         const torch::Device& device) {
  if (mask.defined()) {
    CHECK_EQ(mask.device(), device);
    CHECK_EQ(mask.scalar_type(), torch::kBool);
    CHECK_EQ(mask.sizes(), torch::IntArrayRef({rows}));
  }
}

int32_t get_vector_core_count(c10::DeviceIndex device_index) {
  static std::mutex mu;
  static int32_t cached[64] = {0};
  if (device_index >= 0 && device_index < 64) {
    std::lock_guard<std::mutex> lock(mu);
    if (cached[device_index] > 0) {
      return cached[device_index];
    }
  }
  int64_t vec_cores = 48;
  const aclError err = aclrtGetDeviceInfo(static_cast<uint32_t>(device_index),
                                          ACL_DEV_ATTR_VECTOR_CORE_NUM,
                                          &vec_cores);
  int32_t result = (err == ACL_SUCCESS && vec_cores > 0)
                       ? static_cast<int32_t>(vec_cores)
                       : 48;
  if (device_index >= 0 && device_index < 64) {
    std::lock_guard<std::mutex> lock(mu);
    cached[device_index] = result;
  }
  return result;
}

int32_t choose_num_splits(int64_t rows,
                          int64_t vocab,
                          int32_t vec_cores,
                          int64_t merge_penalty) {
  if (rows <= 0 || vocab < kMinSplitChunk * 2 || vec_cores <= 1) {
    return 1;
  }
  const int64_t max_by_vocab = std::max<int64_t>(1, vocab / kMinSplitChunk);
  const int64_t max_splits = std::min<int64_t>(
      {static_cast<int64_t>(vec_cores), max_by_vocab, kMaxSplits});
  if (max_splits <= 1) {
    return 1;
  }

  // Minimize worst-case per-core elements:
  //   ceil(rows * s / vec_cores) * ceil(vocab / s) + (s > 1 ? merge_penalty :
  //   0)
  int64_t best_s = 1;
  int64_t best_cost = ((rows + vec_cores - 1) / vec_cores) * vocab;
  for (int64_t s = 2; s <= max_splits; ++s) {
    const int64_t tasks = rows * s;
    const int64_t waves = (tasks + vec_cores - 1) / vec_cores;
    const int64_t chunk = (vocab + s - 1) / s;
    const int64_t cost = waves * chunk + merge_penalty;
    if (cost < best_cost) {
      best_cost = cost;
      best_s = s;
    }
  }
  return static_cast<int32_t>(best_s);
}

struct UnpackedRng {
  uint64_t seed_val = 0;
  uint64_t offset_val = 0;
  const uint64_t* seed_ptr = nullptr;
  const uint64_t* offset_ptr = nullptr;
  uint32_t offset_intragraph = 0;
};

UnpackedRng acquire_rng(const torch::Device& device, uint64_t increment) {
  auto* gen = at::check_generator<at_npu::NPUGeneratorImpl>(
      at_npu::detail::getDefaultNPUGenerator(device.index()));
  at_npu::PhiloxNpuState state;
  {
    std::lock_guard<std::mutex> lock(gen->mutex_);
    // Reserve multiples of 4 as expected by PhiloxNpuState convention.
    const uint64_t aligned_inc = std::max<uint64_t>(4, (increment + 3) & ~3ull);
    state = gen->philox_npu_state(aligned_inc);
  }
  UnpackedRng out;
  if (state.captured_) {
    out.seed_ptr =
        reinterpret_cast<const uint64_t*>(state.seed_.ptr->data_ptr());
    out.offset_ptr =
        reinterpret_cast<const uint64_t*>(state.offset_.ptr->data_ptr());
    out.offset_intragraph = state.offset_intragraph_;
  } else {
    out.seed_val = state.seed_.val;
    out.offset_val = state.offset_.val;
  }
  return out;
}

}  // namespace

torch::Tensor random_sample(const torch::Tensor& logits,
                            const torch::Tensor& do_sample) {
  check_sampling_logits(logits, "logits");
  const int64_t rows = logits.size(0);
  const int64_t vocab = logits.size(1);
  const torch::Device device = logits.device();
  check_sampling_mask(do_sample, rows, device);

  const c10_npu::NPUGuard device_guard(device);
  auto output = torch::empty({rows}, logits.options().dtype(torch::kInt64));
  if (rows == 0) {
    return output;
  }

  const auto flat = logits.contiguous();
  const auto mask =
      do_sample.defined() ? do_sample.contiguous() : torch::Tensor();
  const int32_t dtype = logits_dtype_code(flat, "logits");
  const int32_t vec_cores = get_vector_core_count(device.index());
  const int32_t num_splits = choose_num_splits(rows, vocab, vec_cores, 8192);
  const int32_t num_blocks =
      static_cast<int32_t>(std::min<int64_t>(rows * num_splits, vec_cores));

  const UnpackedRng rng = acquire_rng(device, 4);
  const auto stream = c10_npu::getCurrentNPUStream(device.index());

  torch::Tensor tile_scores;
  torch::Tensor tile_tokens;
  if (num_splits > 1) {
    tile_scores = torch::empty({rows, num_splits},
                               logits.options().dtype(torch::kFloat32));
    tile_tokens = torch::empty({rows, num_splits}, output.options());
  }

  sampling_detail::launch_npu_random_sample(
      flat.const_data_ptr(),
      mask.defined()
          ? reinterpret_cast<const uint8_t*>(mask.const_data_ptr<bool>())
          : nullptr,
      rows,
      vocab,
      dtype,
      num_splits,
      num_blocks,
      rng.seed_val,
      rng.offset_val,
      rng.seed_ptr,
      rng.offset_ptr,
      rng.offset_intragraph,
      num_splits > 1 ? tile_scores.mutable_data_ptr<float>() : nullptr,
      num_splits > 1 ? tile_tokens.mutable_data_ptr<int64_t>() : nullptr,
      output.mutable_data_ptr<int64_t>(),
      stream.stream());

  if (num_splits > 1) {
    const int32_t merge_blocks =
        static_cast<int32_t>(std::min<int64_t>(rows, vec_cores));
    sampling_detail::launch_npu_merge_tiles(
        tile_scores.const_data_ptr<float>(),
        tile_tokens.const_data_ptr<int64_t>(),
        nullptr,
        rows,
        1,
        num_splits,
        merge_blocks,
        output.mutable_data_ptr<int64_t>(),
        stream.stream());
  }
  return output;
}

torch::Tensor rejection_sample(const torch::Tensor& target_logits,
                               const torch::Tensor& draft_token_ids,
                               const torch::Tensor& draft_logits,
                               SamplingMode mode,
                               const torch::Tensor& do_sample) {
  check_sampling_logits(target_logits, "target_logits");
  const torch::Device device = target_logits.device();
  CHECK(draft_token_ids.defined());
  CHECK_EQ(draft_token_ids.device(), device);
  CHECK_EQ(draft_token_ids.dim(), 2);
  const int32_t id_dtype = id_dtype_code(draft_token_ids);

  const int64_t batch = draft_token_ids.size(0);
  const int64_t draft_width = draft_token_ids.size(1);
  const int64_t width = draft_width + 1;
  const int64_t vocab = target_logits.size(1);
  CHECK_EQ(target_logits.size(0), batch * width);

  if (draft_logits.defined()) {
    CHECK_EQ(draft_logits.device(), device);
    CHECK_EQ(draft_logits.sizes(),
             torch::IntArrayRef({batch, draft_width, vocab}));
    (void)logits_dtype_code(draft_logits, "draft_logits");
  }
  CHECK(mode == SamplingMode::GREEDY || mode == SamplingMode::RANDOM ||
        mode == SamplingMode::MIXED);
  if (mode == SamplingMode::MIXED || do_sample.defined()) {
    CHECK(do_sample.defined());
    check_sampling_mask(do_sample, batch, device);
  }

  const c10_npu::NPUGuard device_guard(device);
  auto output = torch::empty({batch, width},
                             target_logits.options().dtype(torch::kInt64));
  if (batch == 0) {
    return output;
  }

  // Zero-draft shortcut: just sample the bonus row directly.
  if (draft_width == 0) {
    if (mode == SamplingMode::GREEDY) {
      return random_sample(
                 target_logits,
                 torch::zeros({batch},
                              target_logits.options().dtype(torch::kBool)))
          .unsqueeze(1);
    }
    return random_sample(target_logits, do_sample).unsqueeze(1);
  }

  const auto target = target_logits.contiguous();
  const auto ids = draft_token_ids.contiguous();
  const auto draft =
      draft_logits.defined() ? draft_logits.contiguous() : torch::Tensor();
  const auto mask =
      do_sample.defined() ? do_sample.contiguous() : torch::Tensor();

  const int32_t target_dtype = logits_dtype_code(target, "target_logits");
  const int32_t draft_dtype =
      draft.defined() ? logits_dtype_code(draft, "draft_logits") : target_dtype;
  const int32_t vec_cores = get_vector_core_count(device.index());
  const bool all_greedy = (mode == SamplingMode::GREEDY);
  // In pure RANDOM mode (no greedy rows), Stage 2 never reads stats for bonus
  // rows (col == draft_width), saving 1/(K+1) of Stage 1 HBM bandwidth.
  const bool skip_bonus_rows = (!all_greedy && !mask.defined());

  const int64_t stats_target_rows =
      skip_bonus_rows ? (batch * draft_width) : (batch * width);
  const int64_t draft_rows = draft.defined() ? (batch * draft_width) : 0;
  const int64_t stats_rows = stats_target_rows + draft_rows;
  const int32_t stats_splits =
      choose_num_splits(stats_rows, vocab, vec_cores, 1024);
  const int32_t stats_blocks = static_cast<int32_t>(
      std::min<int64_t>(stats_rows * stats_splits, vec_cores));

  const auto f32_opts = target.options().dtype(torch::kFloat32);
  auto stats = torch::empty({stats_rows, stats_splits, 2}, f32_opts);
  auto stats_tokens =
      torch::empty({stats_rows, stats_splits}, output.options());
  auto positions = torch::empty({batch}, output.options());
  auto normalizers =
      all_greedy ? torch::Tensor() : torch::empty({batch, 2}, f32_opts);

  const auto stream = c10_npu::getCurrentNPUStream(device.index());

  // Stage 1: single-pass online row stats (max, sum_exp, argmax)
  sampling_detail::launch_npu_rejection_stats(
      target.const_data_ptr(),
      draft.defined() ? draft.const_data_ptr() : nullptr,
      stats_target_rows,
      draft_rows,
      draft_width,
      vocab,
      target_dtype,
      draft_dtype,
      stats_splits,
      stats_blocks,
      all_greedy ? 1 : 0,
      skip_bonus_rows ? 1 : 0,
      stats.mutable_data_ptr<float>(),
      stats_tokens.mutable_data_ptr<int64_t>(),
      stream.stream());

  // Stage 2: acceptance check & greedy prefix commit
  const UnpackedRng accept_rng =
      all_greedy ? UnpackedRng{} : acquire_rng(device, 4);
  const int32_t accept_blocks =
      static_cast<int32_t>(std::min<int64_t>(batch, vec_cores));
  sampling_detail::launch_npu_rejection_accept(
      target.const_data_ptr(),
      ids.const_data_ptr(),
      draft.defined() ? draft.const_data_ptr() : nullptr,
      stats.const_data_ptr<float>(),
      stats_tokens.const_data_ptr<int64_t>(),
      mask.defined()
          ? reinterpret_cast<const uint8_t*>(mask.const_data_ptr<bool>())
          : nullptr,
      batch,
      draft_width,
      stats_target_rows,
      vocab,
      target_dtype,
      draft_dtype,
      id_dtype,
      stats_splits,
      accept_blocks,
      all_greedy ? 1 : 0,
      skip_bonus_rows ? 1 : 0,
      accept_rng.seed_val,
      accept_rng.offset_val,
      accept_rng.seed_ptr,
      accept_rng.offset_ptr,
      accept_rng.offset_intragraph,
      positions.mutable_data_ptr<int64_t>(),
      normalizers.defined() ? normalizers.mutable_data_ptr<float>() : nullptr,
      output.mutable_data_ptr<int64_t>(),
      stream.stream());

  // Stage 3: fused residual recovery / bonus Gumbel-Max (random/mixed only)
  if (!all_greedy) {
    const int32_t recover_splits =
        choose_num_splits(batch, vocab, vec_cores, 8192);
    const int32_t recover_blocks = static_cast<int32_t>(
        std::min<int64_t>(batch * recover_splits, vec_cores));
    const UnpackedRng recover_rng = acquire_rng(device, 4);

    torch::Tensor recover_scores;
    torch::Tensor recover_tokens;
    if (recover_splits > 1) {
      recover_scores = torch::empty({batch, recover_splits}, f32_opts);
      recover_tokens = torch::empty({batch, recover_splits}, output.options());
    }

    sampling_detail::launch_npu_rejection_recover(
        target.const_data_ptr(),
        ids.const_data_ptr(),
        draft.defined() ? draft.const_data_ptr() : nullptr,
        positions.const_data_ptr<int64_t>(),
        normalizers.const_data_ptr<float>(),
        batch,
        draft_width,
        vocab,
        target_dtype,
        draft_dtype,
        id_dtype,
        recover_splits,
        recover_blocks,
        recover_rng.seed_val,
        recover_rng.offset_val,
        recover_rng.seed_ptr,
        recover_rng.offset_ptr,
        recover_rng.offset_intragraph,
        recover_splits > 1 ? recover_scores.mutable_data_ptr<float>() : nullptr,
        recover_splits > 1 ? recover_tokens.mutable_data_ptr<int64_t>()
                           : nullptr,
        output.mutable_data_ptr<int64_t>(),
        stream.stream());

    if (recover_splits > 1) {
      const int32_t merge_blocks =
          static_cast<int32_t>(std::min<int64_t>(batch, vec_cores));
      sampling_detail::launch_npu_merge_tiles(
          recover_scores.const_data_ptr<float>(),
          recover_tokens.const_data_ptr<int64_t>(),
          positions.const_data_ptr<int64_t>(),
          batch,
          width,
          recover_splits,
          merge_blocks,
          output.mutable_data_ptr<int64_t>(),
          stream.stream());
    }
  }

  return output;
}

}  // namespace xllm::kernel::npu
