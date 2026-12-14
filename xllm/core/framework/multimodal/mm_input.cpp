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

#include "mm_input.h"

#include <butil/strings/string_number_conversions.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>

#include "core/util/blocking_counter.h"
#include "core/util/threadpool.h"
#include "mm_handler.h"

namespace xllm {
namespace {

struct ProcessTask {
  size_t content_index = 0;
  size_t input_index = 0;
  MMPayload payload;
};

bool is_url_type(const std::string& type) {
  return type == "image_url" || type == "video_url" || type == "audio_url";
}

bool is_binary_data_url(std::string_view url) {
  constexpr std::string_view kPrefix = "data:";
  constexpr std::string_view kMarker = ";binary,";

  if (url.substr(0, kPrefix.size()) != kPrefix) {
    return false;
  }
  const size_t pos = url.find(kMarker);
  if (pos == std::string_view::npos) {
    return false;
  }
  return true;
}

size_t parse_binary_url_size(std::string_view url) {
  constexpr std::string_view kMarker = ";binary,";
  const auto tail = url.substr(url.find(kMarker) + kMarker.size());
  size_t size = 0;
  if (!butil::StringToSizeT(std::string(tail), &size)) {
    LOG(ERROR) << "failed to parse size from url: " << url;
    return 0;
  }
  return size;
}

MMPayload slice_payload(const MMContent& item, MMPayload& payload) {
  std::string_view url;
  if (item.type == "image_url") {
    url = item.image_url.url;
  } else if (item.type == "video_url") {
    url = item.video_url.url;
  } else if (item.type == "audio_url") {
    url = item.audio_url.url;
  } else {
    return {};
  }

  // Only binary data urls (e.g. "data:image/jpeg;binary,1024") consume bytes
  // from the shared payload. HTTP URLs, base64 data URLs, and local/file://
  // paths are loaded by the per-modality handler later, so leave them alone.
  if (!is_binary_data_url(url)) {
    return {};
  }

  const size_t size = parse_binary_url_size(url);
  if (size == 0) {
    return {};
  }
  std::string buf;
  if (!payload.get(buf, size)) {
    LOG(ERROR) << "failed to slice " << size << " bytes from payload";
    return {};
  }
  return MMPayload(std::move(buf));
}

void skip_payload(const MMContent& item, MMPayload& payload) {
  std::string_view url;
  if (item.type == "image_url") {
    url = item.image_url.url;
  } else if (item.type == "video_url") {
    url = item.video_url.url;
  } else if (item.type == "audio_url") {
    url = item.audio_url.url;
  } else {
    return;
  }
  if (!is_binary_data_url(url)) {
    return;
  }
  const size_t size = parse_binary_url_size(url);
  if (size > 0 && !payload.skip(size)) {
    LOG(ERROR) << "failed to skip " << size << " bytes from payload";
  }
}

void apply_uuid_key(const MMContent& content, MMInputItem& item) {
  if (content.uuid.has_value()) {
    item.hash_key = hash_string(content.uuid.value(), /*seed=*/0);
  }
}

}  // namespace

bool MMInput::foreach (MMInputItem::IVisitor& v) const {
  for (const MMInputItem& item : items_) {
    if (!v.visit(item)) {
      return false;
    }
  }
  return true;
}

MMInputTransfer::MMInputTransfer(bool offline) {
  mm_handlers_ = std::make_unique<MMHandlerSet>(offline);
}

ThreadPool& MMInputTransfer::pool() {
  std::call_once(pool_once_, [this] {
    threadpool_ = std::make_unique<ThreadPool>(/*num_threads=*/16,
                                               /*cpu_binding=*/false,
                                               /*name=*/"MMInputTransfer");
  });
  return *threadpool_;
}

MMInputTransfer::~MMInputTransfer() {}

MMErrCode MMInputTransfer::trans(const std::vector<Message>& messages,
                                 MMInput& inputs) {
  return trans_impl(messages, inputs, /*skip_items=*/nullptr);
}

MMErrCode MMInputTransfer::trans(const std::vector<Message>& messages,
                                 MMInput& inputs,
                                 const std::vector<bool>& skip_items) {
  return trans_impl(messages, inputs, &skip_items);
}

MMErrCode MMInputTransfer::trans_impl(const std::vector<Message>& messages,
                                      MMInput& inputs,
                                      const std::vector<bool>* skip_items) {
  inputs.clear();
  std::vector<MMInputItem> ins;
  size_t item_offset = 0;

  for (size_t idx = 0; idx < messages.size(); ++idx) {
    const auto& message = messages[idx];
    const auto* mmc = std::get_if<MMContentVec>(&message.content);
    if (mmc == nullptr) {
      continue;
    }

    MMErrCode code = this->trans_parallel(
        *mmc, ins, inputs.payload(), skip_items, item_offset);
    if (code != MMErrCode::SUCCESS) {
      return code;
    }

    item_offset += ins.size();
    inputs.insert(std::move(ins));
  }
  if (skip_items != nullptr) {
    CHECK_EQ(item_offset, skip_items->size());
  }
  return MMErrCode::SUCCESS;
}

MMErrCode MMInputTransfer::trans_parallel(const MMContentVec& mmc,
                                          std::vector<MMInputItem>& inputs,
                                          MMPayload& payload,
                                          const std::vector<bool>* skip_items,
                                          size_t item_offset) {
  size_t mm_count =
      std::count_if(mmc.begin(), mmc.end(), [](const MMContent& item) {
        return item.type != "text";
      });
  inputs.clear();
  inputs.resize(mm_count);
  std::vector<ProcessTask> tasks;
  tasks.reserve(mm_count);

  size_t out_idx = 0;
  for (size_t idx = 0; idx < mmc.size(); ++idx) {
    const std::string& type = mmc[idx].type;
    if (type == "text") {
      continue;
    }

    const size_t global_idx = item_offset + out_idx;
    if (skip_items != nullptr && global_idx < skip_items->size() &&
        (*skip_items)[global_idx]) {
      if (is_url_type(type)) {
        skip_payload(mmc[idx], payload);
      }
      ++out_idx;
      continue;
    }

    if (is_url_type(type)) {
      tasks.emplace_back(ProcessTask{
          .content_index = idx,
          .input_index = out_idx,
          .payload = slice_payload(mmc[idx], payload),
      });
    } else {
      MMErrCode code =
          mm_handlers_->process(type, mmc[idx], inputs[out_idx], payload);
      if (code != MMErrCode::SUCCESS) {
        return code;
      }
      if (!inputs[out_idx].is_embedding()) {
        apply_uuid_key(mmc[idx], inputs[out_idx]);
      }
    }
    ++out_idx;
  }

  if (tasks.empty()) {
    return MMErrCode::SUCCESS;
  }

  std::atomic<MMErrCode> error{MMErrCode::SUCCESS};
  BlockingCounter counter(static_cast<int32_t>(tasks.size()));
  ThreadPool& threadpool = pool();
  for (size_t i = 0; i < tasks.size(); ++i) {
    threadpool.schedule([&, i]() {
      if (error.load() == MMErrCode::SUCCESS) {
        ProcessTask& t = tasks[i];
        const MMContent& content = mmc[t.content_index];
        MMErrCode code = mm_handlers_->process(
            content.type, content, inputs[t.input_index], t.payload);
        if (code != MMErrCode::SUCCESS) {
          LOG(ERROR) << "process failed at input index " << t.input_index
                     << ", type=" << content.type;
          MMErrCode expected = MMErrCode::SUCCESS;
          error.compare_exchange_strong(expected, code);
        } else if (!inputs[t.input_index].is_embedding()) {
          apply_uuid_key(content, inputs[t.input_index]);
        }
      }
      counter.decrement_count();
    });
  }
  counter.wait();
  return error.load();
}

}  // namespace xllm
