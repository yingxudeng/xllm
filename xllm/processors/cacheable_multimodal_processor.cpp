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

#include "processors/cacheable_multimodal_processor.h"

#include <glog/logging.h>

#include <cstddef>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#include "core/util/hash_util.h"
#include "core/util/timer.h"

namespace xllm {
namespace {

class ProcessorCacheLookupVisitor final : public MMInputItem::IVisitor {
 public:
  ProcessorCacheLookupVisitor(ProcessorCache& cache, size_t item_count);
  bool visit(const MMInputItem& input) override;

  std::vector<std::optional<MMDataItem>> cache_hits_;
  std::vector<MMInputItem> miss_inputs_;

 private:
  ProcessorCache& cache_;
};

class ProcessorCacheInsertVisitor final : public MMDataItem::IVisitor {
 public:
  explicit ProcessorCacheInsertVisitor(ProcessorCache& cache);
  bool visit(MMDataItem& item) override;

 private:
  ProcessorCache& cache_;
};

ProcessorCacheLookupVisitor::ProcessorCacheLookupVisitor(ProcessorCache& cache,
                                                         size_t item_count)
    : cache_(cache) {
  cache_hits_.reserve(item_count);
  miss_inputs_.reserve(item_count);
}

bool ProcessorCacheLookupVisitor::visit(const MMInputItem& input) {
  std::optional<MMDataItem> cache_hit;
  if (!input.is_embedding() && input.hash_key.has_value()) {
    cache_hit = cache_.lookup(input.hash_key.value());
  }
  if (!cache_hit.has_value()) {
    miss_inputs_.emplace_back(input);
  }
  cache_hits_.emplace_back(std::move(cache_hit));
  return true;
}

ProcessorCacheInsertVisitor::ProcessorCacheInsertVisitor(ProcessorCache& cache)
    : cache_(cache) {}

bool ProcessorCacheInsertVisitor::visit(MMDataItem& item) {
  if (!item.is_embedded()) {
    cache_.insert(item.state().schedule_data().key, item);
  }
  return true;
}

}  // namespace

CacheableMultimodalProcessor::CacheableMultimodalProcessor(
    std::unique_ptr<MultimodalProcessorBase> inner,
    int64_t max_cache_items)
    : inner_(std::move(inner)),
      cache_(std::make_unique<ProcessorCache>(max_cache_items)) {
  CHECK(inner_ != nullptr);
}

bool CacheableMultimodalProcessor::process_prompt(
    std::string& prompt,
    MMData& mm_data,
    std::vector<int32_t>& token_ids,
    bool add_special_tokens) {
  return inner_->process_prompt(prompt, mm_data, token_ids, add_special_tokens);
}

bool CacheableMultimodalProcessor::process_prompt_tokens(
    MMData& mm_data,
    std::vector<int32_t>& token_ids) {
  return inner_->process_prompt_tokens(mm_data, token_ids);
}

std::vector<bool> CacheableMultimodalProcessor::process_prompts(
    std::vector<std::string>& prompts,
    std::vector<MMData>& mm_data,
    std::vector<std::vector<int32_t>>& token_ids,
    bool add_special_tokens) {
  return inner_->process_prompts(
      prompts, mm_data, token_ids, add_special_tokens);
}

bool CacheableMultimodalProcessor::process_multimodal(const MMInput& inputs,
                                                      MMData& data) const {
  ProcessorCacheLookupVisitor cache_lookup_visitor(*cache_, inputs.size());
  inputs.foreach (cache_lookup_visitor);

  MMItemVec miss_items;
  MMInput miss_inputs(std::move(cache_lookup_visitor.miss_inputs_));
  if (!miss_inputs.empty()) {
    MMData miss_data;
    if (!inner_->process_multimodal(miss_inputs, miss_data)) {
      return false;
    }
    CHECK_EQ(miss_data.items<MMItemVec>().size(), miss_inputs.size())
        << "Multimodal processor returned mismatched item count.";
    ProcessorCacheInsertVisitor insert(*cache_);
    CHECK(miss_data.foreach (insert));
    miss_items = std::move(miss_data.items<MMItemVec>());
  }
  assemble(cache_lookup_visitor.cache_hits_, std::move(miss_items), data);
  return true;
}

void CacheableMultimodalProcessor::assemble(
    std::vector<std::optional<MMDataItem>>& cache_hits,
    MMItemVec miss_items,
    MMData& data) const {
  uint32_t full_type = MMType::NONE;
  MMItemVec full_items;
  full_items.reserve(cache_hits.size());

  size_t miss_index = 0;
  for (std::optional<MMDataItem>& cache_hit : cache_hits) {
    if (cache_hit.has_value()) {
      MMDataItem& item = cache_hit.value();
      full_type |= item.type();
      full_items.emplace_back(std::move(item));
      continue;
    }

    MMDataItem& produced = miss_items[miss_index++];
    full_type |= produced.type();
    full_items.emplace_back(std::move(produced));
  }

  data.set(full_type, std::move(full_items));
}

Status CacheableMultimodalProcessor::process_mm_input(
    const std::vector<Message>& messages,
    MMInputTransfer& transfer,
    MMInput& inputs,
    MMData& out) const {
  std::vector<std::optional<MMDataItem>> slots;
  std::vector<bool> skip_items;
  std::unordered_map<std::string_view, MMType> seen_uuid_types;
  bool any_non_skipped = false;

  // Pre-fetch client-supplied uuid hits before transfer so hits skip download,
  // decoding, raw hashing, and preprocessing altogether.
  for (const Message& message : messages) {
    const auto* mmc = std::get_if<MMContentVec>(&message.content);
    if (mmc == nullptr) {
      continue;
    }
    for (const MMContent& content : *mmc) {
      if (content.type == "text") {
        continue;
      }
      const MMType expected_type = raw_content_type_to_mm_type(content.type);
      if (expected_type != MMType::NONE && content.uuid.has_value()) {
        const std::string_view uuid_view = content.uuid.value();
        auto [it, inserted] = seen_uuid_types.emplace(uuid_view, expected_type);
        if (!inserted && it->second != expected_type) {
          LOG(ERROR) << "Multimodal input uuid used with conflicting "
                        "modalities within the same request.";
          return {StatusCode::INVALID_ARGUMENT,
                  "Multimodal input uuid cannot be reused across different "
                  "modalities."};
        }
        std::optional<MMDataItem> hit =
            cache_->lookup(hash_string(uuid_view, /*seed=*/0));
        if (hit.has_value()) {
          if (hit->type() != expected_type) {
            LOG(ERROR) << "Multimodal input uuid matched cached item with "
                          "different modality.";
            return {StatusCode::INVALID_ARGUMENT,
                    "Multimodal input uuid was cached with a different "
                    "modality."};
          }
          slots.emplace_back(std::move(hit.value()));
          skip_items.emplace_back(true);
          continue;
        }
      }
      slots.emplace_back(std::nullopt);
      skip_items.emplace_back(false);
      any_non_skipped = true;
    }
  }

  if (slots.empty()) {
    return {};
  }

  if (!any_non_skipped) {
    assemble(slots, {}, out);
    return {};
  }

  Timer load_timer;
  const MMErrCode code = transfer.trans(messages, inputs, skip_items);
  HISTOGRAM_OBSERVE(mm_input_loading_latency_milliseconds,
                    static_cast<int64_t>(load_timer.elapsed_milliseconds()));
  if (code != MMErrCode::SUCCESS) {
    const std::string error_message = MMErrToString(code);
    LOG(ERROR) << error_message;
    return {StatusCode::INVALID_ARGUMENT, error_message};
  }

  MMInput miss_inputs;
  auto& transferred = inputs.mutable_items();
  CHECK_EQ(transferred.size(), skip_items.size());
  miss_inputs.reserve(transferred.size());
  for (size_t i = 0; i < transferred.size(); ++i) {
    if (!skip_items[i]) {
      miss_inputs.insert(std::move(transferred[i]));
    }
  }

  MMItemVec miss_items;
  if (!miss_inputs.empty()) {
    Timer preprocess_timer;
    MMData miss_data;
    const bool ok = process_multimodal(miss_inputs, miss_data);
    HISTOGRAM_OBSERVE(
        mm_preprocess_latency_milliseconds,
        static_cast<int64_t>(preprocess_timer.elapsed_milliseconds()));
    if (!ok) {
      return {StatusCode::INVALID_ARGUMENT,
              "Failed to process multimodal input."};
    }
    CHECK_EQ(miss_data.items<MMItemVec>().size(), miss_inputs.size())
        << "Multimodal processor returned mismatched item count.";
    miss_items = std::move(miss_data.items<MMItemVec>());
  }
  assemble(slots, std::move(miss_items), out);
  return {};
}

}  // namespace xllm
