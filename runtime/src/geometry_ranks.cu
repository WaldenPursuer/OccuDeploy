#include "occudeploy/geometry_ranks.hpp"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <utility>

namespace occudeploy {
namespace {

__device__ bool invert3(float const* m, float* out) {
  float const a = m[0], b = m[1], c = m[2];
  float const d = m[3], e = m[4], f = m[5];
  float const g = m[6], h = m[7], i = m[8];
  float const det =
      a * (e * i - f * h) - b * (d * i - f * g) +
      c * (d * h - e * g);
  if (fabsf(det) < 1e-12F) return false;
  float const inv = 1.0F / det;
  out[0] = (e * i - f * h) * inv;
  out[1] = (c * h - b * i) * inv;
  out[2] = (b * f - c * e) * inv;
  out[3] = (f * g - d * i) * inv;
  out[4] = (a * i - c * g) * inv;
  out[5] = (c * d - a * f) * inv;
  out[6] = (d * h - e * g) * inv;
  out[7] = (b * g - a * h) * inv;
  out[8] = (a * e - b * d) * inv;
  return true;
}

__device__ void mat3_vec(float const* m, float const* v, float* out) {
  out[0] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
  out[1] = m[3] * v[0] + m[4] * v[1] + m[5] * v[2];
  out[2] = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
}

__device__ void mat3_mul_sensor(float const* sensor, float const* b,
                                float* out) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      out[r * 3 + c] = sensor[r * 4] * b[c] +
                       sensor[r * 4 + 1] * b[3 + c] +
                       sensor[r * 4 + 2] * b[6 + c];
}

__global__ void init_indices(int* indices, int count) {
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) indices[i] = i;
}

__global__ void generate_flags(GeometryInput input, GeometryShape shape,
                               std::uint8_t* flags) {
  int const idx = blockIdx.x * blockDim.x + threadIdx.x;
  int const per_bn = shape.depth_bins * shape.height * shape.width;
  int const total = shape.batch * shape.cameras * per_bn;
  if (idx >= total) return;
  int const bn = idx / per_bn;
  int const local = idx % per_bn;
  int const dhw = shape.height * shape.width;
  int const d = local / dhw;
  int const hw = local % dhw;
  float const* source =
      input.frustum + (static_cast<std::int64_t>(d) * dhw + hw) * 3;
  float const* post_rot = input.post_rots + bn * 9;
  float const* post_trans = input.post_trans + bn * 3;
  float const* intrinsic = input.intrinsics + bn * 9;
  float const* sensor = input.sensor_to_key_ego + bn * 16;
  float post_inv[9], intrinsic_inv[9];
  if (!invert3(post_rot, post_inv) || !invert3(intrinsic, intrinsic_inv)) {
    flags[idx] = 0;
    return;
  }
  float point[3] = {source[0] - post_trans[0],
                    source[1] - post_trans[1],
                    source[2] - post_trans[2]};
  float camera[3];
  mat3_vec(post_inv, point, camera);
  camera[0] *= camera[2];
  camera[1] *= camera[2];
  float combine[9], ray[3];
  mat3_mul_sensor(sensor, intrinsic_inv, combine);
  mat3_vec(combine, camera, ray);
  float ego[3] = {
      ray[0] + sensor[3], ray[1] + sensor[7], ray[2] + sensor[11],
  };
  float const* bda = input.bda + (bn / shape.cameras) * 9;
  float augmented[3];
  mat3_vec(bda, ego, augmented);
  int const x = static_cast<int>(
      (augmented[0] - shape.lower_x) / shape.interval_x);
  int const y = static_cast<int>(
      (augmented[1] - shape.lower_y) / shape.interval_y);
  int const z = static_cast<int>(
      (augmented[2] - shape.lower_z) / shape.interval_z);
  flags[idx] = x >= 0 && x < shape.grid_x && y >= 0 &&
               y < shape.grid_y && z >= 0 && z < shape.grid_z;
}

__global__ void gather_pairs(int const* selected, int count,
                             GeometryInput input, GeometryShape shape,
                             int* keys, std::uint64_t* values) {
  int const out = blockIdx.x * blockDim.x + threadIdx.x;
  if (out >= count) return;
  int const idx = selected[out];
  int const per_bn = shape.depth_bins * shape.height * shape.width;
  int const bn = idx / per_bn;
  int const local = idx % per_bn;
  int const dhw = shape.height * shape.width;
  int const d = local / dhw;
  int const hw = local % dhw;
  int const h = hw / shape.width;
  int const w = hw % shape.width;

  float const* source =
      input.frustum + (static_cast<std::int64_t>(d) * dhw + hw) * 3;
  float const* post_rot = input.post_rots + bn * 9;
  float const* post_trans = input.post_trans + bn * 3;
  float const* intrinsic = input.intrinsics + bn * 9;
  float const* sensor = input.sensor_to_key_ego + bn * 16;
  float post_inv[9], intrinsic_inv[9], point[3], camera[3], combine[9],
      ray[3], ego[3];
  invert3(post_rot, post_inv);
  invert3(intrinsic, intrinsic_inv);
  point[0] = source[0] - post_trans[0];
  point[1] = source[1] - post_trans[1];
  point[2] = source[2] - post_trans[2];
  mat3_vec(post_inv, point, camera);
  camera[0] *= camera[2];
  camera[1] *= camera[2];
  mat3_mul_sensor(sensor, intrinsic_inv, combine);
  mat3_vec(combine, camera, ray);
  ego[0] = ray[0] + sensor[3];
  ego[1] = ray[1] + sensor[7];
  ego[2] = ray[2] + sensor[11];
  float const* bda = input.bda + (bn / shape.cameras) * 9;
  float augmented[3];
  mat3_vec(bda, ego, augmented);
  int const x = static_cast<int>(
      (augmented[0] - shape.lower_x) / shape.interval_x);
  int const y = static_cast<int>(
      (augmented[1] - shape.lower_y) / shape.interval_y);
  int const z = static_cast<int>(
      (augmented[2] - shape.lower_z) / shape.interval_z);
  int const batch = bn / shape.cameras;
  keys[out] =
      batch * shape.grid_z * shape.grid_y * shape.grid_x +
      z * shape.grid_y * shape.grid_x + y * shape.grid_x + x;
  int const rank_feat =
      ((bn * shape.height + h) * shape.width + w);
  values[out] = (static_cast<std::uint64_t>(
                     static_cast<std::uint32_t>(idx))
                 << 32) |
                static_cast<std::uint32_t>(rank_feat);
}

__global__ void unpack_values(std::uint64_t const* values, int count,
                              int* ranks_depth, int* ranks_feat) {
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  ranks_depth[i] = static_cast<int>(values[i] >> 32);
  ranks_feat[i] = static_cast<int>(values[i] & 0xffffffffULL);
}

}  // namespace

struct GeometryRanks::Impl {
  std::size_t capacity{};
  int* all_indices{};
  std::uint8_t* flags{};
  int* selected{};
  int* point_count{};
  int* keys_in{};
  int* keys_out{};
  std::uint64_t* values_in{};
  std::uint64_t* values_out{};
  int* ranks_depth{};
  int* ranks_feat{};
  int* unique_keys{};
  int* interval_lengths{};
  int* interval_starts{};
  int* interval_count{};
  void* temp{};
  std::size_t temp_bytes{};
  int* host_point_count{};

  void reset() {
    cudaFree(all_indices);
    cudaFree(flags);
    cudaFree(selected);
    cudaFree(point_count);
    cudaFree(keys_in);
    cudaFree(keys_out);
    cudaFree(values_in);
    cudaFree(values_out);
    cudaFree(ranks_depth);
    cudaFree(ranks_feat);
    cudaFree(unique_keys);
    cudaFree(interval_lengths);
    cudaFree(interval_starts);
    cudaFree(interval_count);
    cudaFree(temp);
    cudaFreeHost(host_point_count);
    *this = {};
  }
};

GeometryRanks::GeometryRanks() : impl_(std::make_unique<Impl>()) {}
GeometryRanks::~GeometryRanks() { impl_->reset(); }
GeometryRanks::GeometryRanks(GeometryRanks&&) noexcept = default;
GeometryRanks& GeometryRanks::operator=(GeometryRanks&&) noexcept = default;

bool GeometryRanks::initialize(std::size_t max_points) {
  impl_->reset();
  if (max_points == 0 || max_points > static_cast<std::size_t>(INT_MAX))
    return false;
  int const count = static_cast<int>(max_points);
#define ALLOC(member, bytes)                                      \
  do {                                                            \
    if (cudaMalloc(reinterpret_cast<void**>(&impl_->member),       \
                   (bytes)) != cudaSuccess) {                      \
      impl_->reset();                                              \
      return false;                                                \
    }                                                             \
  } while (0)
  ALLOC(all_indices, max_points * sizeof(int));
  ALLOC(flags, max_points * sizeof(std::uint8_t));
  ALLOC(selected, max_points * sizeof(int));
  ALLOC(point_count, sizeof(int));
  ALLOC(keys_in, max_points * sizeof(int));
  ALLOC(keys_out, max_points * sizeof(int));
  ALLOC(values_in, max_points * sizeof(std::uint64_t));
  ALLOC(values_out, max_points * sizeof(std::uint64_t));
  ALLOC(ranks_depth, max_points * sizeof(int));
  ALLOC(ranks_feat, max_points * sizeof(int));
  ALLOC(unique_keys, max_points * sizeof(int));
  ALLOC(interval_lengths, max_points * sizeof(int));
  ALLOC(interval_starts, max_points * sizeof(int));
  ALLOC(interval_count, sizeof(int));
#undef ALLOC
  if (cudaMallocHost(reinterpret_cast<void**>(&impl_->host_point_count),
                     sizeof(int)) != cudaSuccess) {
    impl_->reset();
    return false;
  }
  std::size_t select_bytes = 0, sort_bytes = 0, rle_bytes = 0, scan_bytes = 0;
  cub::DeviceSelect::Flagged(
      nullptr, select_bytes, impl_->all_indices, impl_->flags, impl_->selected,
      impl_->point_count, count);
  cub::DeviceRadixSort::SortPairs(
      nullptr, sort_bytes, impl_->keys_in, impl_->keys_out, impl_->values_in,
      impl_->values_out, count);
  cub::DeviceRunLengthEncode::Encode(
      nullptr, rle_bytes, impl_->keys_out, impl_->unique_keys,
      impl_->interval_lengths, impl_->interval_count, count);
  cub::DeviceScan::ExclusiveSum(
      nullptr, scan_bytes, impl_->interval_lengths, impl_->interval_starts,
      count);
  impl_->temp_bytes =
      std::max({select_bytes, sort_bytes, rle_bytes, scan_bytes});
  if (cudaMalloc(&impl_->temp, impl_->temp_bytes) != cudaSuccess) {
    impl_->reset();
    return false;
  }
  impl_->capacity = max_points;
  init_indices<<<(count + 255) / 256, 256>>>(impl_->all_indices, count);
  return cudaGetLastError() == cudaSuccess;
}

bool GeometryRanks::generate(GeometryInput const& input,
                             GeometryShape const& shape,
                             cudaStream_t stream) {
  int const total = shape.batch * shape.cameras * shape.depth_bins *
                    shape.height * shape.width;
  if (total <= 0 || static_cast<std::size_t>(total) > impl_->capacity ||
      !input.frustum || !input.sensor_to_key_ego || !input.intrinsics ||
      !input.post_rots || !input.post_trans || !input.bda)
    return false;
  generate_flags<<<(total + 255) / 256, 256, 0, stream>>>(
      input, shape, impl_->flags);
  if (cudaGetLastError() != cudaSuccess) return false;
  if (cub::DeviceSelect::Flagged(
          impl_->temp, impl_->temp_bytes, impl_->all_indices, impl_->flags,
          impl_->selected, impl_->point_count, total, stream) != cudaSuccess)
    return false;
  if (cudaMemcpyAsync(impl_->host_point_count, impl_->point_count, sizeof(int),
                      cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess)
    return false;
  int const points = *impl_->host_point_count;
  if (points <= 0) {
    return cudaMemsetAsync(
               impl_->interval_count, 0, sizeof(int), stream) == cudaSuccess;
  }
  gather_pairs<<<(points + 255) / 256, 256, 0, stream>>>(
      impl_->selected, points, input, shape, impl_->keys_in, impl_->values_in);
  if (cudaGetLastError() != cudaSuccess) return false;
  if (cub::DeviceRadixSort::SortPairs(
          impl_->temp, impl_->temp_bytes, impl_->keys_in, impl_->keys_out,
          impl_->values_in, impl_->values_out, points, 0, sizeof(int) * 8,
          stream) != cudaSuccess)
    return false;
  unpack_values<<<(points + 255) / 256, 256, 0, stream>>>(
      impl_->values_out, points, impl_->ranks_depth, impl_->ranks_feat);
  if (cudaGetLastError() != cudaSuccess) return false;
  if (cudaMemsetAsync(impl_->interval_lengths, 0,
                      impl_->capacity * sizeof(int), stream) != cudaSuccess)
    return false;
  if (cub::DeviceRunLengthEncode::Encode(
          impl_->temp, impl_->temp_bytes, impl_->keys_out, impl_->unique_keys,
          impl_->interval_lengths, impl_->interval_count, points,
          stream) != cudaSuccess)
    return false;
  return cub::DeviceScan::ExclusiveSum(
             impl_->temp, impl_->temp_bytes, impl_->interval_lengths,
             impl_->interval_starts, points, stream) == cudaSuccess;
}

bool GeometryRanks::read_counts_async(int* host_points, int* host_intervals,
                                      cudaStream_t stream) const {
  if (!host_points || !host_intervals) return false;
  return cudaMemcpyAsync(host_points, impl_->point_count, sizeof(int),
                         cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
         cudaMemcpyAsync(host_intervals, impl_->interval_count, sizeof(int),
                         cudaMemcpyDeviceToHost, stream) == cudaSuccess;
}

RanksView GeometryRanks::view(int points, int intervals) const {
  return {impl_->keys_out,       impl_->ranks_depth, impl_->ranks_feat,
          impl_->interval_starts, impl_->interval_lengths, points, intervals};
}

std::size_t GeometryRanks::capacity() const { return impl_->capacity; }

}  // namespace occudeploy
