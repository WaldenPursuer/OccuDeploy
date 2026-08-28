#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace occudeploy {

// BEVPoolV2 前向：out[rb[p], :] += depth[rd[p]] * feat[rf[p], :]
// - 输入 depth/feat 支持 fp32 / fp16，累加一律 fp32（端侧 INT8/FP16 迁移时
//   保持数值稳定的底线）；输出 fp32。
// - 坐标/索引一律 INT32，不随特征精度改变。
// - out 必须预先清零（atomic 版本累加写，segment 版本对非空段覆盖写）。

struct BevPoolDims {
  int32_t num_points;     // P
  int32_t num_intervals;  // I
  int32_t channels;       // C
  int64_t out_voxels;     // B*Dz*Dy*Dx
};

enum class BevPoolKernel { kAtomicBaseline, kSegmentReduce };

// 返回 cudaGetLastError() 的结果；stream 由调用方管理。
template <typename T>
cudaError_t bevpool_forward(BevPoolKernel kind, const BevPoolDims& dims,
                            const T* depth, const T* feat,
                            const int32_t* ranks_depth,
                            const int32_t* ranks_feat,
                            const int32_t* ranks_bev,
                            const int32_t* interval_starts,
                            const int32_t* interval_lengths, float* out,
                            cudaStream_t stream);

extern template cudaError_t bevpool_forward<float>(
    BevPoolKernel, const BevPoolDims&, const float*, const float*,
    const int32_t*, const int32_t*, const int32_t*, const int32_t*,
    const int32_t*, float*, cudaStream_t);
extern template cudaError_t bevpool_forward<__half>(
    BevPoolKernel, const BevPoolDims&, const __half*, const __half*,
    const int32_t*, const int32_t*, const int32_t*, const int32_t*,
    const int32_t*, float*, cudaStream_t);

}  // namespace occudeploy
