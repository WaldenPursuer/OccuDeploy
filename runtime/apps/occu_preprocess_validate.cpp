#include "occudeploy/jpeg_decode.hpp"
#include "occudeploy/tensor_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

template <typename T>
std::vector<T> read_binary(fs::path const& path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream) throw std::runtime_error("cannot read " + path.string());
  std::size_t bytes = static_cast<std::size_t>(stream.tellg());
  stream.seekg(0);
  std::vector<T> values(bytes / sizeof(T));
  stream.read(reinterpret_cast<char*>(values.data()), bytes);
  return values;
}

bool invert3(float const* m, float* out) {
  double const a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5];
  double const g = m[6], h = m[7], i = m[8];
  double const det =
      a * (e * i - f * h) - b * (d * i - f * g) +
      c * (d * h - e * g);
  if (std::abs(det) < 1e-15) return false;
  out[0] = (e * i - f * h) / det;
  out[1] = (c * h - b * i) / det;
  out[2] = (b * f - c * e) / det;
  out[3] = (f * g - d * i) / det;
  out[4] = (a * i - c * g) / det;
  out[5] = (c * d - a * f) / det;
  out[6] = (d * h - e * g) / det;
  out[7] = (b * g - a * h) / det;
  out[8] = (a * e - b * d) / det;
  return true;
}

int main(int argc, char** argv) {
  try {
    fs::path frame =
        argc > 1 ? fs::path(argv[1]) : "export/hybrid_io/frame_0000";
    fs::path inputs = frame / "inputs";
    std::ifstream path_stream(inputs / "jpeg_paths.txt");
    if (!path_stream) {
      std::cerr << "SKIP: missing jpeg_paths.txt\n";
      return 77;
    }
    std::vector<std::string> paths;
    for (std::string line; std::getline(path_stream, line);)
      if (!line.empty()) paths.push_back(line);
    if (paths.size() != 18)
      throw std::runtime_error("expected 18 JPEG paths");
    double global_max = 0.0, squared = 0.0, reference_energy = 0.0;
    std::size_t values = 0;
    for (int fid = 0; fid < 3; ++fid) {
      std::vector<unsigned char> rgb;
      int width = 0, height = 0;
      for (int cam = 0; cam < 6; ++cam) {
        occudeploy::RgbImage image;
        std::string error;
        if (!occudeploy::decode_jpeg(paths[fid * 6 + cam], &image, &error))
          throw std::runtime_error(error);
        if (cam == 0) {
          width = image.width;
          height = image.height;
        } else if (width != image.width || height != image.height) {
          throw std::runtime_error("inconsistent JPEG dimensions");
        }
        rgb.insert(rgb.end(), image.pixels.begin(), image.pixels.end());
      }
      auto post_rot = read_binary<float>(
          inputs / ("post_rots_frame_" + std::to_string(fid) + ".bin"));
      auto post_trans = read_binary<float>(
          inputs / ("post_trans_frame_" + std::to_string(fid) + ".bin"));
      std::vector<float> inverse(post_rot.size());
      for (int cam = 0; cam < 6; ++cam)
        if (!invert3(post_rot.data() + cam * 9, inverse.data() + cam * 9))
          throw std::runtime_error("post rotation inverse failed");
      unsigned char* d_rgb = nullptr;
      float *d_inverse = nullptr, *d_trans = nullptr, *d_output = nullptr;
      float *d_mean = nullptr, *d_inv_std = nullptr;
      cudaMalloc(&d_rgb, rgb.size());
      cudaMalloc(&d_inverse, inverse.size() * sizeof(float));
      cudaMalloc(&d_trans, post_trans.size() * sizeof(float));
      cudaMalloc(&d_output, 6ULL * 3 * 384 * 704 * sizeof(float));
      cudaMalloc(&d_mean, 3 * sizeof(float));
      cudaMalloc(&d_inv_std, 3 * sizeof(float));
      float mean[3]{123.675F, 116.28F, 103.53F};
      float inv_std[3]{1.0F / 58.395F, 1.0F / 57.12F,
                       1.0F / 57.375F};
      cudaMemcpy(d_rgb, rgb.data(), rgb.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(d_inverse, inverse.data(), inverse.size() * sizeof(float),
                 cudaMemcpyHostToDevice);
      cudaMemcpy(d_trans, post_trans.data(),
                 post_trans.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(d_mean, mean, sizeof(mean), cudaMemcpyHostToDevice);
      cudaMemcpy(d_inv_std, inv_std, sizeof(inv_std),
                 cudaMemcpyHostToDevice);
      if (occudeploy::launch_image_preprocess(
              d_rgb, 6, height, width, d_inverse, d_trans, d_mean, d_inv_std,
              384, 704, d_output, nullptr) != cudaSuccess ||
          cudaDeviceSynchronize() != cudaSuccess)
        throw std::runtime_error("preprocess kernel failed");
      std::vector<float> got(6ULL * 3 * 384 * 704);
      cudaMemcpy(got.data(), d_output, got.size() * sizeof(float),
                 cudaMemcpyDeviceToHost);
      auto ref = read_binary<float>(
          inputs / ("images_frame_" + std::to_string(fid) + ".bin"));
      for (std::size_t i = 0; i < ref.size(); ++i) {
        double const delta = static_cast<double>(got[i]) - ref[i];
        global_max = std::max(global_max, std::abs(delta));
        squared += delta * delta;
        reference_energy += static_cast<double>(ref[i]) * ref[i];
      }
      values += ref.size();
      cudaFree(d_rgb);
      cudaFree(d_inverse);
      cudaFree(d_trans);
      cudaFree(d_output);
      cudaFree(d_mean);
      cudaFree(d_inv_std);
    }
    double const relative_rms =
        std::sqrt(squared / values) /
        std::max(std::sqrt(reference_energy / values), 1e-12);
    std::cout << "{\"max_abs\":" << global_max
              << ",\"relative_rms\":" << relative_rms << "}\n";
    return relative_rms < 0.05 ? 0 : 1;
  } catch (std::exception const& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
