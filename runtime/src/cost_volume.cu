#include "occudeploy/cost_volume.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cfloat>
#include <cstdint>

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

__device__ bool invert3_double(float const* m, double* out) {
  double const a = m[0], b = m[1], c = m[2];
  double const d = m[3], e = m[4], f = m[5];
  double const g = m[6], h = m[7], i = m[8];
  double const det =
      a * (e * i - f * h) - b * (d * i - f * g) +
      c * (d * h - e * g);
  if (fabs(det) < 1e-18) return false;
  double const inv = 1.0 / det;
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

__device__ void mat3_vec_double(double const* m, double const* v,
                                double* out) {
  out[0] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
  out[1] = m[3] * v[0] + m[4] * v[1] + m[5] * v[2];
  out[2] = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
}

__device__ void mat3_mul_transform_double(
    float const* transform, double const* b, double* out) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      out[r * 3 + c] = static_cast<double>(transform[r * 4]) * b[c] +
                       static_cast<double>(transform[r * 4 + 1]) * b[3 + c] +
                       static_cast<double>(transform[r * 4 + 2]) * b[6 + c];
}

__device__ void mat3_vec(float const* m, float const* v, float* out) {
  out[0] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
  out[1] = m[3] * v[0] + m[4] * v[1] + m[5] * v[2];
  out[2] = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
}

__device__ void mat3_mul_transform(float const* transform, float const* b,
                                   float* out) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      out[r * 3 + c] = transform[r * 4] * b[c] +
                       transform[r * 4 + 1] * b[3 + c] +
                       transform[r * 4 + 2] * b[6 + c];
}

__device__ float bilinear(float const* image, int h, int w, float y,
                          float x) {
  int const x0 = static_cast<int>(floorf(x));
  int const y0 = static_cast<int>(floorf(y));
  int const x1 = x0 + 1;
  int const y1 = y0 + 1;
  float const wx = x - x0;
  float const wy = y - y0;
  float value = 0.0F;
  if (x0 >= 0 && x0 < w && y0 >= 0 && y0 < h)
    value += image[y0 * w + x0] * (1.0F - wx) * (1.0F - wy);
  if (x1 >= 0 && x1 < w && y0 >= 0 && y0 < h)
    value += image[y0 * w + x1] * wx * (1.0F - wy);
  if (x0 >= 0 && x0 < w && y1 >= 0 && y1 < h)
    value += image[y1 * w + x0] * (1.0F - wx) * wy;
  if (x1 >= 0 && x1 < w && y1 >= 0 && y1 < h)
    value += image[y1 * w + x1] * wx * wy;
  return value;
}

__global__ void cost_kernel(float const* previous, float const* current,
                            float const* frustum, float const* k2s,
                            float const* intrinsics, float const* post_rots,
                            float const* post_trans, CostVolumeShape shape,
                            float* raw) {
  std::int64_t const spatial =
      static_cast<std::int64_t>(shape.depth_bins) * shape.height * shape.width;
  std::int64_t const total =
      static_cast<std::int64_t>(shape.batch) * shape.cameras * spatial;
  std::int64_t const linear =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear >= total) return;
  int const bn = static_cast<int>(linear / spatial);
  int const local = static_cast<int>(linear % spatial);
  int const d = local / (shape.height * shape.width);
  int const hw = local % (shape.height * shape.width);
  int const h = hw / shape.width;
  int const w = hw % shape.width;

  float const* f = frustum + (static_cast<std::int64_t>(d) * shape.height *
                              shape.width + hw) *
                                 3;
  float const* pr = post_rots + bn * 9;
  float const* pt = post_trans + bn * 3;
  float const* k = intrinsics + bn * 9;
  float const* transform = k2s + bn * 16;
  double pr_inv[9], k_inv[9];
  if (!invert3_double(pr, pr_inv) || !invert3_double(k, k_inv)) {
    raw[linear] = -1e20F;
    return;
  }
  double augmented[3] = {
      static_cast<double>(f[0]) - pt[0],
      static_cast<double>(f[1]) - pt[1],
      static_cast<double>(f[2]) - pt[2]};
  double camera[3];
  mat3_vec_double(pr_inv, augmented, camera);
  camera[0] *= camera[2];
  camera[1] *= camera[2];

  double combine[9], ray[3];
  mat3_mul_transform_double(transform, k_inv, combine);
  mat3_vec_double(combine, camera, ray);
  double adjacent[3] = {
      ray[0] + transform[3],
      ray[1] + transform[7],
      ray[2] + transform[11],
  };
  bool const behind = adjacent[2] < 1e-3F;
  double kd[9];
  for (int j = 0; j < 9; ++j) kd[j] = k[j];
  double projected[3];
  mat3_vec_double(kd, adjacent, projected);
  double uv[2] = {
      projected[0] / projected[2], projected[1] / projected[2]};
  float px = static_cast<float>(
      pr[0] * uv[0] + pr[1] * uv[1] + pt[0]);
  float py = static_cast<float>(
      pr[3] * uv[0] + pr[4] * uv[1] + pt[1]);
  float normalized_x =
      px / (shape.image_width - 1.0F) * 2.0F - 1.0F;
  float normalized_y =
      py / (shape.image_height - 1.0F) * 2.0F - 1.0F;
  if (behind) normalized_x = normalized_y = -2.0F;
  // Preserve grid_sample's operation order instead of algebraically
  // simplifying it; rounding at image boundaries is observable here.
  float const sample_x =
      ((normalized_x + 1.0F) * 0.5F) * (shape.width - 1.0F);
  float const sample_y =
      ((normalized_y + 1.0F) * 0.5F) * (shape.height - 1.0F);
  std::int64_t const feature_plane =
      static_cast<std::int64_t>(shape.height) * shape.width;
  std::int64_t const feature_base =
      static_cast<std::int64_t>(bn) * shape.channels * feature_plane;
  float sum = 0.0F;
  float invalid_probe = 0.0F;
  for (int group = 0; group < shape.channels / 4; ++group) {
    float difference[4];
    for (int lane = 0; lane < 4; ++lane) {
      int const c = group * 4 + lane;
      float const wrapped = bilinear(
          previous +
              feature_base + static_cast<std::int64_t>(c) * feature_plane,
          shape.height, shape.width, sample_y, sample_x);
      if (group == shape.channels / 4 - 1 && lane == 0)
        invalid_probe = wrapped;
      float const curr =
          current[feature_base +
                  static_cast<std::int64_t>(c) * feature_plane + hw];
      difference[lane] = fabsf(curr - wrapped);
    }
    sum += (difference[0] + difference[1]) +
           (difference[2] + difference[3]);
  }
  if (shape.invalid_bias != 0.0F && invalid_probe == 0.0F)
    sum += shape.invalid_bias;
  raw[linear] = -sum;
}

__global__ void softmax_kernel(float const* raw, CostVolumeShape shape,
                               float* output) {
  std::int64_t const pixels =
      static_cast<std::int64_t>(shape.batch) * shape.cameras * shape.height *
      shape.width;
  std::int64_t const linear =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear >= pixels) return;
  int const hw = static_cast<int>(
      linear % (static_cast<std::int64_t>(shape.height) * shape.width));
  int const bn =
      static_cast<int>(linear / (shape.height * shape.width));
  std::int64_t const plane =
      static_cast<std::int64_t>(shape.height) * shape.width;
  std::int64_t const base =
      static_cast<std::int64_t>(bn) * shape.depth_bins * plane + hw;
  float max_value = -FLT_MAX;
  for (int d = 0; d < shape.depth_bins; ++d)
    max_value = fmaxf(max_value, raw[base + d * plane]);
  float denominator = 0.0F;
  for (int d = 0; d < shape.depth_bins; ++d)
    denominator += expf(raw[base + d * plane] - max_value);
  for (int d = 0; d < shape.depth_bins; ++d)
    output[base + d * plane] =
        expf(raw[base + d * plane] - max_value) / denominator;
}

}  // namespace

std::size_t cost_volume_workspace_bytes(CostVolumeShape const& shape) {
  return static_cast<std::size_t>(shape.batch) * shape.cameras *
         shape.depth_bins * shape.height * shape.width * sizeof(float);
}

cudaError_t launch_cost_volume(
    float const* previous_feature, float const* current_feature,
    float const* frustum, float const* current_to_adj_sensor,
    float const* intrinsics, float const* post_rots, float const* post_trans,
    CostVolumeShape const& shape, void* workspace, float* output,
    cudaStream_t stream) {
  if (!previous_feature || !current_feature || !frustum ||
      !current_to_adj_sensor || !intrinsics || !post_rots || !post_trans ||
      !workspace || !output)
    return cudaErrorInvalidValue;
  auto* raw = static_cast<float*>(workspace);
  std::int64_t const costs =
      static_cast<std::int64_t>(shape.batch) * shape.cameras *
      shape.depth_bins * shape.height * shape.width;
  int const threads = 256;
  cost_kernel<<<static_cast<unsigned>((costs + threads - 1) / threads),
                threads, 0, stream>>>(
      previous_feature, current_feature, frustum, current_to_adj_sensor,
      intrinsics, post_rots, post_trans, shape, raw);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  std::int64_t const pixels =
      static_cast<std::int64_t>(shape.batch) * shape.cameras * shape.height *
      shape.width;
  softmax_kernel<<<static_cast<unsigned>((pixels + threads - 1) / threads),
                   threads, 0, stream>>>(raw, shape, output);
  return cudaGetLastError();
}

}  // namespace occudeploy
