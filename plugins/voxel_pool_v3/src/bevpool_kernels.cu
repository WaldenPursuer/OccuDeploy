#include "bevpool_kernels.h"

namespace occudeploy {
namespace {

__device__ __forceinline__ float load_as_float(const float* p, int64_t i) {
  return p[i];
}
__device__ __forceinline__ float load_as_float(const __half* p, int64_t i) {
  return __half2float(p[i]);
}

// Baseline：一个线程负责一个 (point, channel)，atomicAdd 到输出。
// 写法最简单，作为正确性对照与性能下界/上界的实测起点。
template <typename T>
__global__ void bevpool_atomic_kernel(const T* __restrict__ depth,
                                      const T* __restrict__ feat,
                                      const int32_t* __restrict__ rd,
                                      const int32_t* __restrict__ rf,
                                      const int32_t* __restrict__ rb,
                                      int32_t num_points, int32_t channels,
                                      float* __restrict__ out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_points) * channels;
  if (idx >= total) return;
  const int32_t p = static_cast<int32_t>(idx / channels);
  const int32_t c = static_cast<int32_t>(idx % channels);
  const float d = load_as_float(depth, rd[p]);
  const float f = load_as_float(feat, static_cast<int64_t>(rf[p]) * channels + c);
  atomicAdd(&out[static_cast<int64_t>(rb[p]) * channels + c], d * f);
}

// Segment：一个线程负责一个 (interval, channel)，段内串行 fp32 累加后一次写出，
// 无全局原子。对应 BEVPoolv2 的 rank/interval 预计算思路。
template <typename T>
__global__ void bevpool_segment_kernel(const T* __restrict__ depth,
                                       const T* __restrict__ feat,
                                       const int32_t* __restrict__ rd,
                                       const int32_t* __restrict__ rf,
                                       const int32_t* __restrict__ rb,
                                       const int32_t* __restrict__ starts,
                                       const int32_t* __restrict__ lengths,
                                       int32_t num_intervals, int32_t channels,
                                       float* __restrict__ out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_intervals) * channels;
  if (idx >= total) return;
  const int32_t i = static_cast<int32_t>(idx / channels);
  const int32_t c = static_cast<int32_t>(idx % channels);
  const int32_t s = starts[i];
  const int32_t len = lengths[i];
  float acc = 0.f;
  for (int32_t k = 0; k < len; ++k) {
    const int32_t p = s + k;
    acc += load_as_float(depth, rd[p]) *
           load_as_float(feat, static_cast<int64_t>(rf[p]) * channels + c);
  }
  out[static_cast<int64_t>(rb[s]) * channels + c] = acc;
}

constexpr int kBlock = 256;

inline int64_t grid_for(int64_t total) { return (total + kBlock - 1) / kBlock; }

}  // namespace

template <typename T>
cudaError_t bevpool_forward(BevPoolKernel kind, const BevPoolDims& dims,
                            const T* depth, const T* feat,
                            const int32_t* ranks_depth,
                            const int32_t* ranks_feat,
                            const int32_t* ranks_bev,
                            const int32_t* interval_starts,
                            const int32_t* interval_lengths, float* out,
                            cudaStream_t stream) {
  if (dims.num_points == 0 || dims.num_intervals == 0) {
    return cudaSuccess;  // 空输入合法：输出保持全零
  }
  if (kind == BevPoolKernel::kAtomicBaseline) {
    const int64_t total = static_cast<int64_t>(dims.num_points) * dims.channels;
    bevpool_atomic_kernel<T><<<grid_for(total), kBlock, 0, stream>>>(
        depth, feat, ranks_depth, ranks_feat, ranks_bev, dims.num_points,
        dims.channels, out);
  } else {
    const int64_t total =
        static_cast<int64_t>(dims.num_intervals) * dims.channels;
    bevpool_segment_kernel<T><<<grid_for(total), kBlock, 0, stream>>>(
        depth, feat, ranks_depth, ranks_feat, ranks_bev, interval_starts,
        interval_lengths, dims.num_intervals, dims.channels, out);
  }
  return cudaGetLastError();
}

template cudaError_t bevpool_forward<float>(
    BevPoolKernel, const BevPoolDims&, const float*, const float*,
    const int32_t*, const int32_t*, const int32_t*, const int32_t*,
    const int32_t*, float*, cudaStream_t);
template cudaError_t bevpool_forward<__half>(
    BevPoolKernel, const BevPoolDims&, const __half*, const __half*,
    const int32_t*, const int32_t*, const int32_t*, const int32_t*,
    const int32_t*, float*, cudaStream_t);

}  // namespace occudeploy
