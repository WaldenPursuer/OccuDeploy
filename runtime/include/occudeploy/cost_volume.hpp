#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace occudeploy {

struct CostVolumeShape {
  int batch{1};
  int cameras{6};
  int channels{256};
  int depth_bins{88};
  int height{96};
  int width{176};
  int image_height{384};
  int image_width{704};
  float invalid_bias{5.0F};
};

std::size_t cost_volume_workspace_bytes(CostVolumeShape const& shape);

// All pointers are device-resident float32, row-major:
// features [B*N,C,H,W], frustum [D,H,W,3], calibration [B*N,...].
// Output is [B*N,D,H,W] and includes BEVDepth's depth-wise softmax.
cudaError_t launch_cost_volume(
    float const* previous_feature, float const* current_feature,
    float const* frustum, float const* current_to_adj_sensor,
    float const* intrinsics, float const* post_rots, float const* post_trans,
    CostVolumeShape const& shape, void* workspace, float* output,
    cudaStream_t stream);

}  // namespace occudeploy
