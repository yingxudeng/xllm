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

#include "core/framework/multimodal/mm_codec.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <utility>
#include <vector>

#include "core/common/message.h"

namespace xllm {
namespace {

std::string make_wav(int32_t sample_rate, int32_t num_samples) {
  std::string wav;
  auto append = [&wav](uint32_t value, int bytes) {
    for (int byte = 0; byte < bytes; ++byte) {
      wav.push_back(static_cast<char>(value >> (8 * byte)));
    }
  };
  const uint32_t data_size = num_samples * 2;
  wav.append("RIFF");
  append(36 + data_size, 4);
  wav.append("WAVEfmt ");
  append(16, 4);
  append(1, 2);
  append(1, 2);
  append(sample_rate, 4);
  append(sample_rate * 2, 4);
  append(2, 2);
  append(16, 2);
  wav.append("data");
  append(data_size, 4);
  wav.append(data_size, '\0');
  return wav;
}

}  // namespace

TEST(FFmpegAudioDecoderTest, DurationBudgetBoundsDecoding) {
  const std::string wav = make_wav(/*sample_rate=*/8000, /*num_samples=*/8000);
  // The near-end limit also covers resampler output rejected during flush.
  for (double budget : {0.5, 0.999}) {
    torch::Tensor tensor;
    AudioMetadata meta;
    FFmpegAudioDecoder decoder(budget);
    EXPECT_FALSE(decoder.decode(wav, tensor, meta));
    EXPECT_FALSE(tensor.defined());
    EXPECT_GT(meta.duration, budget);
  }
  {
    torch::Tensor tensor;
    AudioMetadata meta;
    FFmpegAudioDecoder decoder(/*max_duration_s=*/1.0);
    ASSERT_TRUE(decoder.decode(wav, tensor, meta));
    EXPECT_EQ(tensor.numel(), 16000);
    EXPECT_DOUBLE_EQ(meta.duration, 1.0);
  }
  {
    torch::Tensor tensor;
    AudioMetadata meta;
    FFmpegAudioDecoder decoder;
    ASSERT_TRUE(decoder.decode(wav, tensor, meta));
    EXPECT_EQ(tensor.numel(), 16000);
    EXPECT_DOUBLE_EQ(meta.duration, 1.0);
  }
}

std::string make_mjpeg_video(
    const std::vector<std::pair<int32_t, int32_t>>& frame_sizes) {
  std::string stream;
  for (size_t i = 0; i < frame_sizes.size(); ++i) {
    cv::Mat frame(frame_sizes[i].second,
                  frame_sizes[i].first,
                  CV_8UC3,
                  cv::Scalar(static_cast<double>((i * 40) % 256),
                             static_cast<double>((i * 70 + 20) % 256),
                             static_cast<double>((i * 90 + 50) % 256)));
    std::vector<uchar> encoded;
    CHECK(cv::imencode(".jpg", frame, encoded));
    stream.append(reinterpret_cast<const char*>(encoded.data()),
                  encoded.size());
  }
  return stream;
}

TEST(OpenCVImageDecoderTest, ZeroCopyDecodeOwnsBuffer) {
  cv::Mat image(32, 48, CV_8UC3, cv::Scalar(10, 20, 30));
  std::vector<uchar> encoded;
  ASSERT_TRUE(cv::imencode(".png", image, encoded));
  std::string raw(reinterpret_cast<const char*>(encoded.data()),
                  encoded.size());
  torch::Tensor decoded;
  OpenCVImageDecoder decoder;
  ASSERT_TRUE(decoder.decode(raw, decoded));
  raw.clear();
  EXPECT_EQ(decoded.sizes(), (std::vector<int64_t>{3, 32, 48}));
  EXPECT_EQ(decoded.scalar_type(), torch::kUInt8);
  // BGR(10, 20, 30) -> RGB(30, 20, 10)
  EXPECT_EQ(decoded[0][0][0].item<uint8_t>(), 30);
  EXPECT_EQ(decoded[1][0][0].item<uint8_t>(), 20);
  EXPECT_EQ(decoded[2][0][0].item<uint8_t>(), 10);
}

TEST(FFmpegVideoDecoderTest, SamplesMjpegWithoutFrameCountMetadata) {
  const std::string video = make_mjpeg_video({{16, 16}, {16, 16}, {16, 16}});
  const VideoFrameSelector selector{.select =
                                        [](const VideoMetadata& metadata) {
                                          return std::vector<int64_t>{
                                              0, metadata.total_num_frames - 1};
                                        },
                                    .match_opencv_rgb = true};
  constexpr uint64_t kTwoFramesBytes = 2 * 3 * 16 * 16;
  using Status = SampledVideoDecodeStatus;
  FFmpegVideoDecoder decoder;
  torch::Tensor frames;
  VideoMetadata metadata;

  EXPECT_EQ(decoder.decode_sampled(video,
                                   selector,
                                   frames,
                                   metadata,
                                   kTwoFramesBytes,
                                   kTwoFramesBytes - 1),
            Status::VIDEO_LIMIT);
  EXPECT_FALSE(frames.defined());

  ASSERT_EQ(
      decoder.decode_sampled(
          video, selector, frames, metadata, kTwoFramesBytes, kTwoFramesBytes),
      Status::SUCCESS);
  EXPECT_EQ(frames.sizes(), (std::vector<int64_t>{2, 3, 16, 16}));
  EXPECT_EQ(metadata.total_num_frames, 3);
  EXPECT_TRUE(metadata.frames_preselected);
  EXPECT_TRUE(torch::equal(metadata.frame_indices, torch::tensor({0, 2})));
}

TEST(FFmpegVideoDecoderTest, RejectsShapeChangesInUnselectedFrames) {
  const std::string video = make_mjpeg_video({{16, 16}, {32, 16}, {16, 16}});
  const VideoFrameSelector selector{
      .select = [](const VideoMetadata&) { return std::vector<int64_t>{0, 2}; },
      .match_opencv_rgb = true};
  constexpr uint64_t kTwoFramesBytes = 2 * 3 * 16 * 16;
  using Status = SampledVideoDecodeStatus;
  FFmpegVideoDecoder decoder;
  torch::Tensor frames;
  VideoMetadata metadata;

  EXPECT_EQ(
      decoder.decode_sampled(
          video, selector, frames, metadata, kTwoFramesBytes, kTwoFramesBytes),
      Status::DECODE_ERROR);
  EXPECT_FALSE(frames.defined());
}

}  // namespace xllm

namespace xllm {

// ============================================================
// ImageURL / VideoURL / AudioURL struct tests
// ============================================================

TEST(ImageUrlTest, DefaultHeadersEmpty) {
  ImageURL url;
  url.url = "http://example.com/img.jpg";
  EXPECT_TRUE(url.headers.empty());
  EXPECT_EQ("http://example.com/img.jpg", url.url);
}

TEST(ImageUrlTest, SetHeaders) {
  ImageURL url;
  url.url = "http://example.com/img.jpg";
  url.headers["Authorization"] = "Bearer abc";
  url.headers["Referer"] = "https://ref.com";
  EXPECT_EQ(2, url.headers.size());
  EXPECT_EQ("Bearer abc", url.headers["Authorization"]);
  EXPECT_EQ("https://ref.com", url.headers["Referer"]);
}

TEST(VideoUrlTest, DefaultHeadersEmpty) {
  VideoURL url;
  url.url = "http://example.com/video.mp4";
  EXPECT_TRUE(url.headers.empty());
}

TEST(AudioUrlTest, DefaultHeadersEmpty) {
  AudioURL url;
  url.url = "http://example.com/audio.mp3";
  EXPECT_TRUE(url.headers.empty());
}

// ============================================================
// MMContent struct with headers
// ============================================================

TEST(MMContentTest, ImageUrlWithHeaders) {
  ImageURL img;
  img.url = "http://example.com/img.jpg";
  img.headers["Authorization"] = "Bearer test";

  MMContent content("image_url", img);
  EXPECT_EQ("image_url", content.type);
  EXPECT_EQ("http://example.com/img.jpg", content.image_url.url);
  EXPECT_EQ(1, content.image_url.headers.size());
  EXPECT_EQ("Bearer test", content.image_url.headers["Authorization"]);
}

TEST(MMContentTest, ImageUrlWithoutHeaders) {
  ImageURL img;
  img.url = "http://example.com/img.jpg";

  MMContent content("image_url", img);
  EXPECT_TRUE(content.image_url.headers.empty());
}

}  // namespace xllm
