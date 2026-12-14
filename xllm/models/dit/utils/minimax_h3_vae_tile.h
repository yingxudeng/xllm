/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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
#include <torch/torch.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xllm::minimax_h3_vae_tile {

struct TileAxisLayout {
  std::vector<int64_t> starts;
  std::vector<int64_t> lengths;
  std::vector<int64_t> overlaps;
};

inline TileAxisLayout plan_tile_axis_layout(int64_t length,
                                            int64_t tile_size,
                                            int64_t minimum_overlap,
                                            int64_t spatial_ratio) {
  if (tile_size >= length) {
    return {{0}, {length}, {}};
  }
  int64_t tile_count = (length + tile_size - 1) / tile_size;
  while (tile_size * tile_count - minimum_overlap * (tile_count - 1) - length <
         0) {
    ++tile_count;
  }
  std::vector<int64_t> overlaps(static_cast<size_t>(tile_count - 1),
                                minimum_overlap);
  const int64_t remaining =
      tile_size * tile_count - minimum_overlap * (tile_count - 1) - length;
  for (int64_t unit = 0; unit < remaining / spatial_ratio; ++unit) {
    overlaps[static_cast<size_t>(unit % (tile_count - 1))] += spatial_ratio;
  }
  std::vector<int64_t> starts;
  starts.reserve(static_cast<size_t>(tile_count));
  starts.emplace_back(0);
  for (int64_t tile = 0; tile < tile_count - 1; ++tile) {
    starts.emplace_back(starts.back() + tile_size -
                        overlaps[static_cast<size_t>(tile)]);
  }
  return {std::move(starts),
          std::vector<int64_t>(static_cast<size_t>(tile_count), tile_size),
          std::move(overlaps)};
}

struct BlendOverlapWeights {
  torch::Tensor left;
  torch::Tensor right;
};

using BlendOverlapWeightCache =
    std::unordered_map<int64_t, BlendOverlapWeights>;

inline torch::Tensor blend_overlap(
    const torch::Tensor& left,
    const torch::Tensor& right,
    int64_t extent,
    int64_t dimension,
    bool cast_left_tail = false,
    BlendOverlapWeightCache* weight_cache = nullptr) {
  const int64_t blend_extent =
      std::min({left.size(dimension), right.size(dimension), extent});
  BlendOverlapWeights local_weights;
  BlendOverlapWeights& weights =
      weight_cache != nullptr ? (*weight_cache)[blend_extent] : local_weights;
  if (!weights.left.defined()) {
    const torch::Tensor positions =
        torch::arange(blend_extent, right.options());
    weights.left = 1.0 - positions / static_cast<double>(blend_extent);
    weights.right = positions / static_cast<double>(blend_extent);
  }
  std::vector<int64_t> shape(static_cast<size_t>(right.dim()), 1);
  shape[static_cast<size_t>(dimension)] = blend_extent;
  const torch::Tensor left_weight = weights.left.view(shape);
  const torch::Tensor right_weight = weights.right.view(shape);
  torch::Tensor left_tail =
      left.slice(dimension, left.size(dimension) - blend_extent);
  if (cast_left_tail) {
    left_tail = left_tail.to(right.scalar_type());
  }
  torch::Tensor right_head = right.slice(dimension, 0, blend_extent);
  torch::Tensor blended = left_tail * left_weight + right_head * right_weight;
  if (blend_extent == right.size(dimension)) {
    return blended;
  }
  return torch::cat({blended, right.slice(dimension, blend_extent)}, dimension);
}

using TileGrid = std::vector<std::vector<torch::Tensor>>;

inline torch::Tensor stitch_spatial_tiles(
    const TileGrid& tiles,
    const std::vector<int64_t>& height_overlaps,
    const std::vector<int64_t>& width_overlaps,
    std::optional<torch::ScalarType> blend_dtype = std::nullopt,
    bool write_direct = false) {
  const torch::Tensor& first_tile = tiles.front().front();
  const int64_t height_dim = first_tile.dim() - 2;
  const int64_t width_dim = height_dim + 1;
  // This stitch uses one device and blend dtype for all tiles.
  BlendOverlapWeightCache cached_weights;
  BlendOverlapWeightCache* weight_cache =
      write_direct ? &cached_weights : nullptr;
  std::vector<int64_t> row_offsets;
  std::vector<int64_t> column_offsets;
  torch::Tensor canvas;
  if (write_direct) {
    CHECK_EQ(height_overlaps.size() + 1, tiles.size());
    CHECK_EQ(width_overlaps.size() + 1, tiles.front().size());
    const auto make_offsets = [](const std::vector<int64_t>& overlaps,
                                 const auto& tile_length) {
      std::vector<int64_t> offsets;
      offsets.reserve(overlaps.size() + 2);
      offsets.emplace_back(0);
      for (size_t index = 0; index < overlaps.size(); ++index) {
        const int64_t kept_length = tile_length(index) - overlaps[index];
        CHECK_GE(kept_length, 0);
        offsets.emplace_back(offsets.back() + kept_length);
      }
      offsets.emplace_back(offsets.back() + tile_length(overlaps.size()));
      return offsets;
    };
    row_offsets = make_offsets(height_overlaps, [&](size_t row) {
      return tiles[row].front().size(height_dim);
    });
    column_offsets = make_offsets(width_overlaps, [&](size_t column) {
      return tiles.front()[column].size(width_dim);
    });
    std::vector<int64_t> shape = first_tile.sizes().vec();
    shape[static_cast<size_t>(height_dim)] = row_offsets.back();
    shape[static_cast<size_t>(width_dim)] = column_offsets.back();
    canvas = torch::empty(shape,
                          first_tile.options().dtype(
                              blend_dtype.value_or(first_tile.scalar_type())));
  }

  std::vector<torch::Tensor> result_rows;
  result_rows.reserve(write_direct ? 0 : tiles.size());
  for (size_t row = 0; row < tiles.size(); ++row) {
    std::vector<torch::Tensor> result_row;
    result_row.reserve(write_direct ? 0 : tiles[row].size());
    for (size_t column = 0; column < tiles[row].size(); ++column) {
      torch::Tensor tile = tiles[row][column];
      if (blend_dtype) {
        tile = tile.to(*blend_dtype);
      }
      if (row > 0) {
        tile = blend_overlap(tiles[row - 1][column],
                             tile,
                             height_overlaps[row - 1],
                             height_dim,
                             blend_dtype.has_value(),
                             weight_cache);
      }
      if (column > 0) {
        tile = blend_overlap(tiles[row][column - 1],
                             tile,
                             width_overlaps[column - 1],
                             width_dim,
                             blend_dtype.has_value(),
                             weight_cache);
      }
      if (row + 1 < tiles.size()) {
        tile = tile.slice(height_dim,
                          /*start=*/0,
                          tile.size(height_dim) - height_overlaps[row]);
      }
      if (column + 1 < tiles[row].size()) {
        tile = tile.slice(width_dim,
                          /*start=*/0,
                          tile.size(width_dim) - width_overlaps[column]);
      }
      if (write_direct) {
        torch::Tensor destination =
            canvas
                .narrow(height_dim,
                        row_offsets[row],
                        row_offsets[row + 1] - row_offsets[row])
                .narrow(width_dim,
                        column_offsets[column],
                        column_offsets[column + 1] - column_offsets[column]);
        CHECK(destination.sizes() == tile.sizes());
        destination.copy_(tile);
      } else {
        result_row.emplace_back(std::move(tile));
      }
    }
    if (!write_direct) {
      result_rows.emplace_back(torch::cat(result_row, width_dim));
    }
  }
  if (write_direct) {
    return canvas;
  }
  return torch::cat(result_rows, height_dim);
}

inline int64_t tile_slots_per_rank(int64_t task_count, int64_t world_size) {
  CHECK_GT(task_count, 0);
  CHECK_GT(world_size, 0);
  return task_count / world_size + (task_count % world_size != 0 ? 1 : 0);
}

// The stride keeps each rank's batch on its existing task assignment.
// Only dim 0 is batched. A change in tile shape starts a separate forward.
template <typename GetTile, typename RunTile, typename ConsumeTile>
void forward_tile_batches(int64_t first_task,
                          int64_t task_count,
                          int64_t task_stride,
                          int64_t tile_batch_size,
                          const GetTile& get_tile,
                          const RunTile& run_tile,
                          const ConsumeTile& consume_tile) {
  CHECK_GT(task_stride, 0);
  CHECK_GT(tile_batch_size, 0);
  std::vector<torch::Tensor> inputs;
  inputs.reserve(static_cast<size_t>(tile_batch_size));
  for (int64_t task_index = first_task; task_index < task_count;) {
    const int64_t batch_start = task_index;
    inputs.clear();
    inputs.emplace_back(get_tile(task_index));
    task_index += task_stride;
    while (task_index < task_count &&
           static_cast<int64_t>(inputs.size()) < tile_batch_size) {
      torch::Tensor tile = get_tile(task_index);
      if (tile.sizes() != inputs.front().sizes()) {
        break;
      }
      inputs.emplace_back(std::move(tile));
      task_index += task_stride;
    }
    const int64_t tile_count = static_cast<int64_t>(inputs.size());
    if (tile_count == 1) {
      consume_tile(batch_start, run_tile(inputs.front()));
      continue;
    }

    const int64_t samples_per_tile = inputs.front().size(/*dim=*/0);
    const torch::Tensor outputs = run_tile(torch::cat(inputs, /*dim=*/0));
    CHECK_EQ(outputs.size(/*dim=*/0), tile_count * samples_per_tile);
    for (int64_t index = 0; index < tile_count; ++index) {
      consume_tile(batch_start + index * task_stride,
                   outputs.narrow(
                       /*dim=*/0, index * samples_per_tile, samples_per_tile));
    }
  }
}

// Size and copy callbacks allow a caller to pack output directly into its
// rank-local buffer before communication.
template <typename GetTile,
          typename RunTile,
          typename GatherTiles,
          typename GetOutputShape,
          typename CopyOutput>
torch::Tensor forward_and_allgather_tiles(
    int64_t task_count,
    int64_t local_tile_capacity,
    int64_t world_size,
    int64_t rank,
    const GetTile& get_tile,
    const RunTile& run_tile,
    int64_t tile_batch_size,
    const GatherTiles& gather_tiles,
    const GetOutputShape& get_output_shape,
    const CopyOutput& copy_output) {
  CHECK_GE(task_count, world_size);
  CHECK_EQ(local_tile_capacity, tile_slots_per_rank(task_count, world_size));
  CHECK_GE(rank, 0);
  CHECK_LT(rank, world_size);
  torch::Tensor local_tiles;
  int64_t local_tile_count = 0;
  const auto store_tile = [&](int64_t /*task_index*/,
                              const torch::Tensor& tile) {
    if (!local_tiles.defined()) {
      std::vector<int64_t> shape = get_output_shape(tile);
      shape.insert(shape.begin(), local_tile_capacity);
      local_tiles = torch::empty(shape, tile.options());
    }
    copy_output(tile, local_tiles[local_tile_count]);
    ++local_tile_count;
  };
  // Owner = task % world_size, slot = task / world_size.
  forward_tile_batches(rank,
                       task_count,
                       world_size,
                       tile_batch_size,
                       get_tile,
                       run_tile,
                       store_tile);
  if (local_tile_count < local_tile_capacity) {
    local_tiles.slice(/*dim=*/0, local_tile_count).zero_();
  }

  torch::Tensor gathered_tiles = gather_tiles(local_tiles);
  std::vector<int64_t> expected_shape = local_tiles.sizes().vec();
  expected_shape.insert(expected_shape.begin(), world_size);
  CHECK(gathered_tiles.sizes().vec() == expected_shape);
  CHECK(gathered_tiles.device() == local_tiles.device());
  CHECK(gathered_tiles.scalar_type() == local_tiles.scalar_type());
  return gathered_tiles;
}

template <typename GetTile, typename RunTile, typename GatherTiles>
torch::Tensor forward_and_allgather_tiles(int64_t task_count,
                                          int64_t local_tile_capacity,
                                          int64_t world_size,
                                          int64_t rank,
                                          const GetTile& get_tile,
                                          const RunTile& run_tile,
                                          int64_t tile_batch_size,
                                          const GatherTiles& gather_tiles) {
  return forward_and_allgather_tiles(
      task_count,
      local_tile_capacity,
      world_size,
      rank,
      get_tile,
      run_tile,
      tile_batch_size,
      gather_tiles,
      [](const torch::Tensor& tile) { return tile.sizes().vec(); },
      [](const torch::Tensor& tile, const torch::Tensor& output) {
        CHECK(tile.sizes() == output.sizes());
        CHECK(tile.device() == output.device());
        CHECK(tile.scalar_type() == output.scalar_type());
        output.copy_(tile);
      });
}

inline torch::Tensor get_gathered_tile(const torch::Tensor& gathered_tiles,
                                       int64_t task_index) {
  const int64_t world_size = gathered_tiles.size(/*dim=*/0);
  return gathered_tiles[task_index % world_size][task_index / world_size];
}

struct TileGridOptions {
  int64_t tile_batch_size;
  bool pad_small_grid = false;
  bool root_only = false;
};

// Coordinates are spatial. get_tile returns the whole tile tensor and the
// forward only batches on dim 0. Other dimensions are opaque to this scheduler.
template <typename Group, typename GetTile, typename RunTile>
TileGrid forward_tile_grid(size_t rows,
                           size_t columns,
                           const TileGridOptions& options,
                           Group* group,
                           const GetTile& get_tile,
                           const RunTile& run_tile) {
  CHECK_GT(rows, 0);
  CHECK_GT(columns, 0);
  const int64_t column_count = static_cast<int64_t>(columns);
  const int64_t tile_count = static_cast<int64_t>(rows) * column_count;
  const auto get_indexed_tile = [&](int64_t tile_index) {
    return get_tile(static_cast<size_t>(tile_index / column_count),
                    static_cast<size_t>(tile_index % column_count));
  };

  torch::Tensor gathered;
  const int64_t world_size = group == nullptr ? 1 : group->world_size();
  if (group != nullptr && (options.pad_small_grid ||
                           (world_size > 1 && tile_count >= world_size))) {
    // Repeated tasks let every rank participate even on a small tile grid.
    const int64_t task_count = std::max(tile_count, world_size);
    const int64_t rank = group->rank();
    gathered = forward_and_allgather_tiles(
        task_count,
        tile_slots_per_rank(task_count, world_size),
        world_size,
        rank,
        [&](int64_t task_index) {
          return get_indexed_tile(std::min(task_index, tile_count - 1));
        },
        run_tile,
        options.tile_batch_size,
        [group](const torch::Tensor& local_tiles) {
          return group->allgather_base_sync(local_tiles);
        });
    if (options.root_only && rank != 0) {
      return {};
    }
  }

  TileGrid tiles(rows);
  for (std::vector<torch::Tensor>& row : tiles) {
    row.resize(columns);
  }
  const auto store_tile = [&](int64_t tile_index, torch::Tensor tile) {
    tiles[static_cast<size_t>(tile_index / column_count)]
         [static_cast<size_t>(tile_index % column_count)] = std::move(tile);
  };
  if (gathered.defined()) {
    for (int64_t tile_index = 0; tile_index < tile_count; ++tile_index) {
      store_tile(tile_index, get_gathered_tile(gathered, tile_index));
    }
  } else {
    forward_tile_batches(/*first_task=*/0,
                         tile_count,
                         /*task_stride=*/1,
                         options.tile_batch_size,
                         get_indexed_tile,
                         run_tile,
                         store_tile);
  }
  return tiles;
}

}  // namespace xllm::minimax_h3_vae_tile

namespace xllm::minimax_h3_video {

// Execution limit, not a model parameter. Set before use; all VAE ranks
// must use the same value.
struct VideoDecodeOptions {
  int64_t max_window_clips;
};

// Two half-open ranges on the decoded tile's T axis: [begin, begin + count).
struct FrameSelection {
  int64_t first_begin = 0;
  int64_t first_count = 0;
  int64_t second_begin = 0;
  int64_t second_count = 0;
};

// Derived plan. Capacity includes padding slots and is equal on every rank.
struct TileWindow {
  int64_t clip_count = 0;
  int64_t local_tile_capacity = 0;
};

inline FrameSelection retained_frames(int64_t frame_count,
                                      int64_t section_frame_count,
                                      int64_t pre_padding) {
  CHECK_GE(frame_count, 0);
  CHECK_GT(section_frame_count, 0);
  CHECK_GE(pre_padding, 0);
  CHECK_LE(section_frame_count, std::numeric_limits<int64_t>::max() / 2);
  const int64_t first_end = std::min(frame_count, section_frame_count);
  const int64_t second_end = std::min(frame_count, 2 * section_frame_count);
  const int64_t first_begin = std::min(pre_padding, first_end);
  const int64_t second_span =
      second_end - std::min(section_frame_count, second_end);
  const int64_t second_count = std::max<int64_t>(0, second_span - pre_padding);
  const int64_t second_begin = second_end - second_count;
  return FrameSelection{
      .first_begin = first_begin,
      .first_count = first_end - first_begin,
      .second_begin = second_begin,
      .second_count = second_count,
  };
}

inline TileWindow plan_tile_window(int64_t remaining_clip_count,
                                   int64_t tiles_per_clip,
                                   int64_t world_size,
                                   const VideoDecodeOptions& options) {
  CHECK_GT(remaining_clip_count, 0);
  CHECK_GT(tiles_per_clip, 0);
  CHECK_GT(world_size, 0);
  CHECK_GT(options.max_window_clips, 0);

  const int64_t window_clip_count =
      std::min(remaining_clip_count, options.max_window_clips);
  CHECK_LE(window_clip_count,
           std::numeric_limits<int64_t>::max() / tiles_per_clip);
  const int64_t task_count = window_clip_count * tiles_per_clip;
  return TileWindow{
      .clip_count = window_clip_count,
      .local_tile_capacity =
          minimax_h3_vae_tile::tile_slots_per_rank(task_count, world_size),
  };
}

inline void copy_retained_frames(const torch::Tensor& source,
                                 const torch::Tensor& output,
                                 const FrameSelection& selection) {
  CHECK_EQ(source.dim(), 5) << "Expected [B,C,T,H,W] tiles";
  CHECK_EQ(output.dim(), 5);
  CHECK(source.device() == output.device());
  CHECK(source.scalar_type() == output.scalar_type());
  CHECK(!source.is_alias_of(output));
  CHECK_GE(selection.first_begin, 0);
  CHECK_GE(selection.first_count, 0);
  CHECK_GE(selection.second_begin, 0);
  CHECK_GE(selection.second_count, 0);
  CHECK_LE(selection.first_begin, source.size(/*dim=*/2));
  CHECK_LE(selection.first_count,
           source.size(/*dim=*/2) - selection.first_begin);
  CHECK_LE(selection.second_begin, source.size(/*dim=*/2));
  CHECK_LE(selection.second_count,
           source.size(/*dim=*/2) - selection.second_begin);
  CHECK_EQ(output.size(/*dim=*/2),
           selection.first_count + selection.second_count);
  for (int64_t dimension : {0, 1, 3, 4}) {
    CHECK_EQ(source.size(dimension), output.size(dimension));
  }
  if (selection.first_count > 0) {
    output.narrow(/*dim=*/2, /*start=*/0, selection.first_count)
        .copy_(source.narrow(
            /*dim=*/2, selection.first_begin, selection.first_count));
  }
  if (selection.second_count > 0) {
    output.narrow(/*dim=*/2, selection.first_count, selection.second_count)
        .copy_(source.narrow(
            /*dim=*/2, selection.second_begin, selection.second_count));
  }
}

// Gather retained frames for each window, then assemble clips in order.
template <typename GetTile,
          typename GatherTiles,
          typename AssembleClip,
          typename RunTile = std::identity>
void decode_tile_windows(int64_t clip_count,
                         int64_t tiles_per_clip,
                         int64_t world_size,
                         int64_t rank,
                         const FrameSelection& selection,
                         const VideoDecodeOptions& options,
                         const GetTile& get_tile,
                         const GatherTiles& gather_tiles,
                         const AssembleClip& assemble_clip,
                         int64_t tile_batch_size = 1,
                         const RunTile& run_tile = {}) {
  CHECK_GT(clip_count, 0);
  CHECK_GT(world_size, 0);
  CHECK_GE(rank, 0);
  CHECK_LT(rank, world_size);
  CHECK_GE(tiles_per_clip, world_size);

  const auto get_packed_shape = [&selection](const torch::Tensor& tile) {
    CHECK_EQ(tile.dim(), 5);
    std::vector<int64_t> shape = tile.sizes().vec();
    shape[2] = selection.first_count + selection.second_count;
    return shape;
  };
  const auto copy_packed_tile = [&selection](const torch::Tensor& tile,
                                             const torch::Tensor& output) {
    copy_retained_frames(tile, output, selection);
  };

  for (int64_t first_clip_index = 0; first_clip_index < clip_count;) {
    const TileWindow window = plan_tile_window(
        clip_count - first_clip_index, tiles_per_clip, world_size, options);
    const int64_t task_count = window.clip_count * tiles_per_clip;
    const auto get_window_tile = [&](int64_t task_index) {
      return get_tile(first_clip_index + task_index / tiles_per_clip,
                      task_index % tiles_per_clip);
    };
    torch::Tensor gathered_tiles =
        minimax_h3_vae_tile::forward_and_allgather_tiles(
            task_count,
            window.local_tile_capacity,
            world_size,
            rank,
            get_window_tile,
            run_tile,
            tile_batch_size,
            gather_tiles,
            get_packed_shape,
            copy_packed_tile);
    for (int64_t window_clip_index = 0; window_clip_index < window.clip_count;
         ++window_clip_index) {
      std::vector<torch::Tensor> tiles;
      tiles.reserve(static_cast<size_t>(tiles_per_clip));
      for (int64_t tile_index = 0; tile_index < tiles_per_clip; ++tile_index) {
        const int64_t task_index =
            window_clip_index * tiles_per_clip + tile_index;
        tiles.emplace_back(
            minimax_h3_vae_tile::get_gathered_tile(gathered_tiles, task_index));
      }
      assemble_clip(first_clip_index + window_clip_index, tiles);
    }
    first_clip_index += window.clip_count;
  }
}

}  // namespace xllm::minimax_h3_video
