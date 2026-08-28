#include "occudeploy/tensor_ops.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace occudeploy {
namespace {

__global__ void bzyxc_to_bczyx(float const* input, float* output, int depth,
                               int height, int width, int channels,
                               std::int64_t count) {
  std::int64_t const out =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out >= count) return;
  int const x = out % width;
  std::int64_t tmp = out / width;
  int const y = tmp % height;
  tmp /= height;
  int const z = tmp % depth;
  tmp /= depth;
  int const c = tmp % channels;
  int const b = tmp / channels;
  std::int64_t const in =
      ((((static_cast<std::int64_t>(b) * depth + z) * height + y) * width +
        x) *
           channels +
       c);
  output[out] = input[in];
}

__device__ float cubic_weight(float distance) {
  float const t = fabsf(distance);
  if (t <= 1.0F) return (1.5F * t - 2.5F) * t * t + 1.0F;
  if (t < 2.0F) return ((-0.5F * t + 2.5F) * t - 4.0F) * t + 2.0F;
  return 0.0F;
}

__device__ float sample_rgb(unsigned char const* image, int height, int width,
                            float y, float x, int channel) {
  int const base_x = static_cast<int>(floorf(x));
  int const base_y = static_cast<int>(floorf(y));
  float sum = 0.0F, weight_sum = 0.0F;
  for (int j = -1; j <= 2; ++j) {
    int const yy = max(0, min(height - 1, base_y + j));
    float const wy = cubic_weight(y - (base_y + j));
    for (int i = -1; i <= 2; ++i) {
      int const xx = max(0, min(width - 1, base_x + i));
      float const weight = wy * cubic_weight(x - (base_x + i));
      sum += static_cast<float>(
                 image[(yy * width + xx) * 3 + channel]) *
             weight;
      weight_sum += weight;
    }
  }
  return fminf(255.0F, fmaxf(0.0F, sum / weight_sum));
}

__global__ void image_preprocess_kernel(
    unsigned char const* rgb, int cameras, int source_height, int source_width,
    float const* inverse_post_rots, float const* post_trans,
    float const* mean, float const* inv_std, int output_height,
    int output_width, float* output) {
  std::int64_t const count = static_cast<std::int64_t>(cameras) * 3 *
                             output_height * output_width;
  std::int64_t const idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  int const x = idx % output_width;
  std::int64_t tmp = idx / output_width;
  int const y = tmp % output_height;
  tmp /= output_height;
  int const channel = tmp % 3;
  int const camera = tmp / 3;
  float const* inv = inverse_post_rots + camera * 9;
  float const* trans = post_trans + camera * 3;
  // Pillow resize uses pixel-center coordinates.
  float const ox = x + 0.5F - trans[0];
  float const oy = y + 0.5F - trans[1];
  float const source_x = inv[0] * ox + inv[1] * oy - 0.5F;
  float const source_y = inv[3] * ox + inv[4] * oy - 0.5F;
  // BEVDet loads with PIL (RGB). mmcv's in-place normalize path preserves the
  // effective RGB ordering for this pipeline.
  int const source_channel = 2 - channel;
  float value = sample_rgb(
      rgb + static_cast<std::int64_t>(camera) * source_height * source_width *
                3,
      source_height, source_width, source_y, source_x, source_channel);
  output[idx] = (value - mean[channel]) * inv_std[channel];
}

}  // namespace

cudaError_t launch_bzyxc_to_bczyx(float const* input, float* output,
                                  int batch, int depth, int height, int width,
                                  int channels, cudaStream_t stream) {
  if (!input || !output || batch <= 0 || depth <= 0 || height <= 0 ||
      width <= 0 || channels <= 0)
    return cudaErrorInvalidValue;
  std::int64_t const count = static_cast<std::int64_t>(batch) * depth *
                             height * width * channels;
  bzyxc_to_bczyx<<<static_cast<unsigned>((count + 255) / 256), 256, 0,
                    stream>>>(input, output, depth, height, width, channels,
                              count);
  return cudaGetLastError();
}

cudaError_t launch_image_preprocess(
    unsigned char const* rgb, int cameras, int source_height, int source_width,
    float const* inverse_post_rots, float const* post_trans,
    float const* mean, float const* inv_std, int output_height,
    int output_width, float* output, cudaStream_t stream) {
  if (!rgb || !inverse_post_rots || !post_trans || !mean || !inv_std ||
      !output)
    return cudaErrorInvalidValue;
  std::int64_t const count = static_cast<std::int64_t>(cameras) * 3 *
                             output_height * output_width;
  image_preprocess_kernel<<<
      static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
      rgb, cameras, source_height, source_width, inverse_post_rots, post_trans,
      mean, inv_std, output_height, output_width, output);
  return cudaGetLastError();
}

}  // namespace occudeploy
