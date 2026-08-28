#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace occudeploy {

// Row-major matrices.  Frame/camera packing follows BEVDet:
// [frame][camera][row][column].
bool compute_sensor_to_key_ego(float const* sensor_to_ego,
                               float const* ego_to_global, int frames,
                               int cameras, float* sensor_to_key_ego,
                               std::string* error = nullptr);

// curr_to_adj_sensor[f] = inverse(global_adj * sensor_adj) *
//                         (global_curr * sensor_curr), f in [0,frames-2].
bool compute_curr_to_adj_sensor(float const* sensor_to_ego,
                                float const* ego_to_global, int frames,
                                int cameras, float* curr_to_adj_sensor,
                                std::string* error = nullptr);

// Build BEVDepth's exact 27-value per-camera input.  key_sensor_to_key_ego
// points to cameras*4*4; the other tensors refer to the frame being encoded.
void build_mlp_input(float const* intrinsic, float const* post_rot,
                     float const* post_trans, float const* bda,
                     float const* key_sensor_to_key_ego, int cameras,
                     float* mlp_input);

}  // namespace occudeploy
