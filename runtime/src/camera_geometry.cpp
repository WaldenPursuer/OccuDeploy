#include "occudeploy/camera_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace occudeploy {
namespace {

void mul4(float const* a, float const* b, float* out) {
  float tmp[16]{};
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      for (int k = 0; k < 4; ++k)
        tmp[r * 4 + c] += a[r * 4 + k] * b[k * 4 + c];
  std::memcpy(out, tmp, sizeof(tmp));
}

bool invert4(float const* m, float* inv) {
  double a[4][8]{};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) a[r][c] = m[r * 4 + c];
    a[r][r + 4] = 1.0;
  }
  for (int c = 0; c < 4; ++c) {
    int pivot = c;
    for (int r = c + 1; r < 4; ++r)
      if (std::abs(a[r][c]) > std::abs(a[pivot][c])) pivot = r;
    if (std::abs(a[pivot][c]) < 1e-12) return false;
    if (pivot != c)
      for (int j = 0; j < 8; ++j) std::swap(a[pivot][j], a[c][j]);
    double const scale = a[c][c];
    for (double& value : a[c]) value /= scale;
    for (int r = 0; r < 4; ++r) {
      if (r == c) continue;
      double const factor = a[r][c];
      for (int j = 0; j < 8; ++j) a[r][j] -= factor * a[c][j];
    }
  }
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      inv[r * 4 + c] = static_cast<float>(a[r][c + 4]);
  return true;
}

float const* matrix(float const* base, int frame, int cam, int cameras) {
  return base + (static_cast<std::size_t>(frame) * cameras + cam) * 16;
}

float* matrix(float* base, int frame, int cam, int cameras) {
  return base + (static_cast<std::size_t>(frame) * cameras + cam) * 16;
}

}  // namespace

bool compute_sensor_to_key_ego(float const* sensor_to_ego,
                               float const* ego_to_global, int frames,
                               int cameras, float* sensor_to_key_ego,
                               std::string* error) {
  if (!sensor_to_ego || !ego_to_global || !sensor_to_key_ego || frames <= 0 ||
      cameras <= 0) {
    if (error) *error = "invalid sensor-to-key-ego arguments";
    return false;
  }
  float global_to_key_ego[16];
  if (!invert4(matrix(ego_to_global, 0, 0, cameras),
               global_to_key_ego)) {
    if (error) *error = "singular key ego-to-global matrix";
    return false;
  }
  for (int frame = 0; frame < frames; ++frame) {
    for (int cam = 0; cam < cameras; ++cam) {
      float sensor_to_global[16];
      mul4(matrix(ego_to_global, frame, cam, cameras),
           matrix(sensor_to_ego, frame, cam, cameras), sensor_to_global);
      mul4(global_to_key_ego, sensor_to_global,
           matrix(sensor_to_key_ego, frame, cam, cameras));
    }
  }
  return true;
}

bool compute_curr_to_adj_sensor(float const* sensor_to_ego,
                                float const* ego_to_global, int frames,
                                int cameras, float* curr_to_adj_sensor,
                                std::string* error) {
  if (!sensor_to_ego || !ego_to_global || !curr_to_adj_sensor || frames < 2 ||
      cameras <= 0) {
    if (error) *error = "invalid current-to-adjacent arguments";
    return false;
  }
  for (int frame = 0; frame < frames - 1; ++frame) {
    for (int cam = 0; cam < cameras; ++cam) {
      float curr_global[16], adj_global[16], global_to_adj[16];
      mul4(matrix(ego_to_global, frame, cam, cameras),
           matrix(sensor_to_ego, frame, cam, cameras), curr_global);
      mul4(matrix(ego_to_global, frame + 1, cam, cameras),
           matrix(sensor_to_ego, frame + 1, cam, cameras), adj_global);
      if (!invert4(adj_global, global_to_adj)) {
        if (error) *error = "singular adjacent sensor matrix";
        return false;
      }
      mul4(global_to_adj, curr_global,
           matrix(curr_to_adj_sensor, frame, cam, cameras));
    }
  }
  return true;
}

void build_mlp_input(float const* intrinsic, float const* post_rot,
                     float const* post_trans, float const* bda,
                     float const* key_sensor_to_key_ego, int cameras,
                     float* mlp_input) {
  for (int cam = 0; cam < cameras; ++cam) {
    float const* k = intrinsic + cam * 9;
    float const* r = post_rot + cam * 9;
    float const* t = post_trans + cam * 3;
    float const* s = key_sensor_to_key_ego + cam * 16;
    float* out = mlp_input + cam * 27;
    out[0] = k[0];
    out[1] = k[4];
    out[2] = k[2];
    out[3] = k[5];
    out[4] = r[0];
    out[5] = r[1];
    out[6] = t[0];
    out[7] = r[3];
    out[8] = r[4];
    out[9] = t[1];
    out[10] = bda[0];
    out[11] = bda[1];
    out[12] = bda[3];
    out[13] = bda[4];
    out[14] = bda[8];
    int offset = 15;
    for (int row = 0; row < 3; ++row)
      for (int col = 0; col < 4; ++col)
        out[offset++] = s[row * 4 + col];
  }
}

}  // namespace occudeploy
