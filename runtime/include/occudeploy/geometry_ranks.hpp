#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>

namespace occudeploy {

struct GeometryShape {
  int batch{1};
  int cameras{6};
  int depth_bins{88};
  int height{24};
  int width{44};
  int grid_x{200};
  int grid_y{200};
  int grid_z{16};
  float lower_x{-40.0F};
  float lower_y{-40.0F};
  float lower_z{-1.0F};
  float interval_x{0.4F};
  float interval_y{0.4F};
  float interval_z{0.4F};
};

struct GeometryInput {
  float const* frustum{nullptr};           // [D,H,W,3]
  float const* sensor_to_key_ego{nullptr}; // [B,N,4,4]
  float const* intrinsics{nullptr};        // [B,N,3,3]
  float const* post_rots{nullptr};         // [B,N,3,3]
  float const* post_trans{nullptr};        // [B,N,3]
  float const* bda{nullptr};               // [B,3,3]
};

struct RanksView {
  int const* ranks_bev{nullptr};
  int const* ranks_depth{nullptr};
  int const* ranks_feat{nullptr};
  int const* interval_starts{nullptr};
  int const* interval_lengths{nullptr};
  int points{0};
  int intervals{0};
};

// Owns all max-capacity work/output buffers. initialize() is the only method
// that allocates; generate() performs no cudaMalloc and returns just P/I to
// the host after the caller synchronizes the stream.
class GeometryRanks {
 public:
  GeometryRanks();
  ~GeometryRanks();
  GeometryRanks(GeometryRanks const&) = delete;
  GeometryRanks& operator=(GeometryRanks const&) = delete;
  GeometryRanks(GeometryRanks&&) noexcept;
  GeometryRanks& operator=(GeometryRanks&&) noexcept;

  bool initialize(std::size_t max_points);
  bool generate(GeometryInput const& input, GeometryShape const& shape,
                cudaStream_t stream);
  bool read_counts_async(int* host_points, int* host_intervals,
                         cudaStream_t stream) const;
  RanksView view(int points, int intervals) const;
  std::size_t capacity() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace occudeploy
