#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace occudeploy {

cudaError_t launch_bzyxc_to_bczyx(float const* input, float* output,
                                  int batch, int depth, int height, int width,
                                  int channels, cudaStream_t stream);

// Convert packed uint8 RGB HWC images to normalized float NCHW while applying
// the affine post transform used by BEVDet (bilinear, zero outside).
cudaError_t launch_image_preprocess(
    unsigned char const* rgb, int cameras, int source_height, int source_width,
    float const* inverse_post_rots, float const* post_trans,
    float const* mean, float const* inv_std, int output_height,
    int output_width, float* output, cudaStream_t stream);

}  // namespace occudeploy
