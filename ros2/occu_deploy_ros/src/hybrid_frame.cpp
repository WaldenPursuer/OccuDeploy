#include "occu_deploy_ros/hybrid_frame.hpp"

#include "occudeploy/jpeg_decode.hpp"
#include "occudeploy/tensor_ops.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <fstream>
#include <future>
#include <stdexcept>
#include <utility>

namespace occu_deploy_ros {
namespace {

constexpr int kCameras = 6;
constexpr int kTemporal = 3;
constexpr int kOutH = 384;
constexpr int kOutW = 704;
constexpr std::size_t kImageElems =
    static_cast<std::size_t>(kCameras) * 3 * kOutH * kOutW;
constexpr std::size_t kClasses = 18;

struct DeviceFloats {
  float* ptr{nullptr};
  std::size_t n{0};

  ~DeviceFloats() { release(); }
  DeviceFloats() = default;
  DeviceFloats(DeviceFloats const&) = delete;
  DeviceFloats& operator=(DeviceFloats const&) = delete;
  DeviceFloats(DeviceFloats&& other) noexcept { *this = std::move(other); }
  DeviceFloats& operator=(DeviceFloats&& other) noexcept {
    if (this != &other) {
      release();
      ptr = other.ptr;
      n = other.n;
      other.ptr = nullptr;
      other.n = 0;
    }
    return *this;
  }

  float* get() const { return ptr; }
  void release() {
    if (ptr) cudaFree(ptr);
    ptr = nullptr;
    n = 0;
  }
  bool reserve(std::size_t count) {
    release();
    if (cudaMalloc(&ptr, count * sizeof(float)) != cudaSuccess) return false;
    n = count;
    return true;
  }
  bool upload(std::vector<float> const& host) {
    if (!reserve(host.size())) return false;
    return cudaMemcpy(ptr, host.data(), host.size() * sizeof(float),
                      cudaMemcpyHostToDevice) == cudaSuccess;
  }
  // Steal ownership into void* slot (caller owns thereafter).
  void* detach() {
    void* out = ptr;
    ptr = nullptr;
    n = 0;
    return out;
  }
};

std::vector<float> read_f32(std::string const& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  in.seekg(0, std::ios::end);
  auto const bytes = static_cast<std::size_t>(in.tellg());
  in.seekg(0, std::ios::beg);
  if (bytes % sizeof(float) != 0)
    throw std::runtime_error("bad float file size: " + path);
  std::vector<float> data(bytes / sizeof(float));
  in.read(reinterpret_cast<char*>(data.data()),
          static_cast<std::streamsize>(bytes));
  return data;
}

std::vector<std::string> read_lines(std::string const& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("cannot read " + path);
  std::vector<std::string> lines;
  for (std::string line; std::getline(stream, line);)
    if (!line.empty()) lines.push_back(line);
  return lines;
}

bool invert3(float const* m, float* out) {
  double const a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5];
  double const g = m[6], h = m[7], i = m[8];
  double const det =
      a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (std::abs(det) < 1e-15) return false;
  out[0] = static_cast<float>((e * i - f * h) / det);
  out[1] = static_cast<float>((c * h - b * i) / det);
  out[2] = static_cast<float>((b * f - c * e) / det);
  out[3] = static_cast<float>((f * g - d * i) / det);
  out[4] = static_cast<float>((a * i - c * g) / det);
  out[5] = static_cast<float>((c * d - a * f) / det);
  out[6] = static_cast<float>((d * h - e * g) / det);
  out[7] = static_cast<float>((b * g - a * h) / det);
  out[8] = static_cast<float>((a * e - b * d) / det);
  return true;
}

bool file_exists(std::string const& path) {
  std::ifstream in(path);
  return static_cast<bool>(in);
}

bool prepare_compact_images(std::string const& frame_dir,
                            HybridFrameBundle* bundle, std::string* error) {
  auto jpeg_paths =
      read_lines(frame_dir + "/inputs/jpeg_paths.txt");
  if (jpeg_paths.size() != 18) {
    if (error) *error = "expected 18 JPEG paths";
    return false;
  }

  std::array<occudeploy::RgbImage, 18> images;
  std::array<std::string, 18> errors;
  std::array<std::future<bool>, 18> futures;
  for (std::size_t i = 0; i < jpeg_paths.size(); ++i) {
    futures[i] = std::async(std::launch::async, [&, i] {
      return occudeploy::decode_jpeg(jpeg_paths[i], &images[i], &errors[i]);
    });
  }
  for (std::size_t i = 0; i < jpeg_paths.size(); ++i) {
    if (!futures[i].get()) {
      if (error) *error = errors[i];
      return false;
    }
  }
  int const width = images.front().width;
  int const height = images.front().height;
  std::array<std::vector<unsigned char>, 3> frames;
  for (int fid = 0; fid < kTemporal; ++fid) {
    for (int cam = 0; cam < kCameras; ++cam) {
      auto const& image = images[fid * kCameras + cam];
      if (image.width != width || image.height != height) {
        if (error) *error = "inconsistent JPEG dimensions";
        return false;
      }
      frames[fid].insert(frames[fid].end(), image.pixels.begin(),
                         image.pixels.end());
    }
  }

  float mean[3]{123.675F, 116.28F, 103.53F};
  float inv_std[3]{1.0F / 58.395F, 1.0F / 57.12F, 1.0F / 57.375F};
  float *d_mean = nullptr, *d_inv_std = nullptr;
  cudaStream_t stream{};
  if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) !=
          cudaSuccess ||
      cudaMalloc(&d_mean, sizeof(mean)) != cudaSuccess ||
      cudaMalloc(&d_inv_std, sizeof(inv_std)) != cudaSuccess ||
      cudaMemcpyAsync(d_mean, mean, sizeof(mean), cudaMemcpyHostToDevice,
                      stream) != cudaSuccess ||
      cudaMemcpyAsync(d_inv_std, inv_std, sizeof(inv_std),
                      cudaMemcpyHostToDevice, stream) != cudaSuccess) {
    if (error) *error = "cuda setup for image preprocess failed";
    return false;
  }

  bool ok = true;
  for (int fid = 0; fid < kTemporal && ok; ++fid) {
    float* dest = const_cast<float*>(bundle->view.images[fid]);
    if (!dest) {
      if (error) *error = "image device buffer missing before preprocess";
      ok = false;
      break;
    }
    auto post_rot = read_f32(frame_dir + "/inputs/post_rots_frame_" +
                             std::to_string(fid) + ".bin");
    auto post_trans = read_f32(frame_dir + "/inputs/post_trans_frame_" +
                               std::to_string(fid) + ".bin");
    std::vector<float> inverse(post_rot.size());
    for (int camera = 0; camera < kCameras; ++camera)
      ok = ok && invert3(post_rot.data() + camera * 9,
                         inverse.data() + camera * 9);

    unsigned char* d_rgb = nullptr;
    float *d_inverse = nullptr, *d_post_trans = nullptr;
    ok = ok && cudaMalloc(&d_rgb, frames[fid].size()) == cudaSuccess &&
         cudaMalloc(&d_inverse, inverse.size() * sizeof(float)) ==
             cudaSuccess &&
         cudaMalloc(&d_post_trans, post_trans.size() * sizeof(float)) ==
             cudaSuccess &&
         cudaMemcpyAsync(d_rgb, frames[fid].data(), frames[fid].size(),
                         cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(d_inverse, inverse.data(),
                         inverse.size() * sizeof(float),
                         cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(d_post_trans, post_trans.data(),
                         post_trans.size() * sizeof(float),
                         cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         occudeploy::launch_image_preprocess(
             d_rgb, kCameras, height, width, d_inverse, d_post_trans, d_mean,
             d_inv_std, kOutH, kOutW, dest, stream) == cudaSuccess;
    if (ok) ok = cudaStreamSynchronize(stream) == cudaSuccess;
    cudaFree(d_rgb);
    cudaFree(d_inverse);
    cudaFree(d_post_trans);
  }

  cudaFree(d_mean);
  cudaFree(d_inv_std);
  cudaStreamDestroy(stream);
  if (!ok && error) *error = "compact JPEG preprocess failed";
  return ok;
}

}  // namespace

HybridFrameBuffers::HybridFrameBuffers(HybridFrameBuffers&& other) noexcept {
  *this = std::move(other);
}

HybridFrameBuffers& HybridFrameBuffers::operator=(
    HybridFrameBuffers&& other) noexcept {
  if (this == &other) return *this;
  release();
  images = other.images;
  sensor = other.sensor;
  intrinsics = other.intrinsics;
  post_rots = other.post_rots;
  post_trans = other.post_trans;
  mlp = other.mlp;
  curr_to_adj = other.curr_to_adj;
  bda = other.bda;
  frustum = other.frustum;
  cv_frustum = other.cv_frustum;
  other.images = {};
  other.sensor = {};
  other.intrinsics = {};
  other.post_rots = {};
  other.post_trans = {};
  other.mlp = {};
  other.curr_to_adj = {};
  other.bda = nullptr;
  other.frustum = nullptr;
  other.cv_frustum = nullptr;
  return *this;
}

void HybridFrameBuffers::release() {
  auto free_slot = [](void*& p) {
    if (p) {
      cudaFree(p);
      p = nullptr;
    }
  };
  for (auto& p : images) free_slot(p);
  for (auto& p : sensor) free_slot(p);
  for (auto& p : intrinsics) free_slot(p);
  for (auto& p : post_rots) free_slot(p);
  for (auto& p : post_trans) free_slot(p);
  for (auto& p : mlp) free_slot(p);
  for (auto& p : curr_to_adj) free_slot(p);
  free_slot(bda);
  free_slot(frustum);
  free_slot(cv_frustum);
}

HybridFrameBuffers::~HybridFrameBuffers() { release(); }

bool loadHybridFrame(std::string const& frame_dir,
                     std::string const& shared_dir, HybridFrameBundle* out,
                     std::string* error) {
  if (!out) return false;
  out->buffers.release();
  out->view = {};

  try {
    std::string const in = frame_dir + "/inputs";
    DeviceFloats tmp;

    for (int fid = 0; fid < kTemporal; ++fid) {
      std::string const image_path =
          in + "/images_frame_" + std::to_string(fid) + ".bin";
      if (file_exists(image_path)) {
        if (!tmp.upload(read_f32(image_path))) {
          if (error) *error = "upload images failed: " + image_path;
          return false;
        }
        out->view.images[fid] = tmp.get();
        out->buffers.images[fid] = tmp.detach();
      }

      auto upload_named = [&](std::string const& name, void** slot,
                              float const** view_slot) {
        if (!tmp.upload(read_f32(in + "/" + name))) {
          throw std::runtime_error("upload failed: " + name);
        }
        *view_slot = tmp.get();
        *slot = tmp.detach();
      };

      upload_named("sensor2keyego_frame_" + std::to_string(fid) + ".bin",
                   &out->buffers.sensor[fid],
                   &out->view.sensor_to_key_ego[fid]);
      upload_named("intrinsics_frame_" + std::to_string(fid) + ".bin",
                   &out->buffers.intrinsics[fid], &out->view.intrinsics[fid]);
      upload_named("post_rots_frame_" + std::to_string(fid) + ".bin",
                   &out->buffers.post_rots[fid], &out->view.post_rots[fid]);
      upload_named("post_trans_frame_" + std::to_string(fid) + ".bin",
                   &out->buffers.post_trans[fid], &out->view.post_trans[fid]);
      upload_named("mlp_input_frame_" + std::to_string(fid) + ".bin",
                   &out->buffers.mlp[fid], &out->view.mlp_input[fid]);
      if (fid < 2) {
        upload_named("curr2adjsensor_frame_" + std::to_string(fid) + ".bin",
                     &out->buffers.curr_to_adj[fid],
                     &out->view.current_to_adj_sensor[fid]);
      }
    }

    std::string frustum_path = in + "/frustum.bin";
    if (!file_exists(frustum_path) && !shared_dir.empty())
      frustum_path = shared_dir + "/frustum.bin";
    std::string cv_frustum_path = in + "/cv_frustum.bin";
    if (!file_exists(cv_frustum_path) && !shared_dir.empty())
      cv_frustum_path = shared_dir + "/cv_frustum.bin";

    if (!tmp.upload(read_f32(in + "/bda.bin"))) {
      if (error) *error = "upload bda failed";
      return false;
    }
    out->view.bda = tmp.get();
    out->buffers.bda = tmp.detach();

    if (!tmp.upload(read_f32(frustum_path))) {
      if (error) *error = "upload frustum failed";
      return false;
    }
    out->view.frustum = tmp.get();
    out->buffers.frustum = tmp.detach();

    if (!tmp.upload(read_f32(cv_frustum_path))) {
      if (error) *error = "upload cv_frustum failed";
      return false;
    }
    out->view.cv_frustum = tmp.get();
    out->buffers.cv_frustum = tmp.detach();

    bool need_jpeg = false;
    for (int fid = 0; fid < kTemporal; ++fid) {
      if (!out->view.images[fid]) need_jpeg = true;
    }
    if (need_jpeg) {
      for (int fid = 0; fid < kTemporal; ++fid) {
        if (out->view.images[fid]) continue;
        if (!tmp.reserve(kImageElems)) {
          if (error) *error = "reserve image buffer failed";
          return false;
        }
        out->view.images[fid] = tmp.get();
        out->buffers.images[fid] = tmp.detach();
      }
      if (!prepare_compact_images(frame_dir, out, error)) return false;
    }
    return true;
  } catch (std::exception const& ex) {
    if (error) *error = ex.what();
    out->buffers.release();
    out->view = {};
    return false;
  }
}

bool loadHybridGeometry(std::string const& frame_dir,
                        std::string const& shared_dir, HybridFrameBundle* out,
                        std::string* error) {
  // Reuse loadHybridFrame path but force image slots empty then reserve only.
  if (!out) return false;
  out->buffers.release();
  out->view = {};
  try {
    std::string const in = frame_dir + "/inputs";
    DeviceFloats tmp;
    auto upload_named = [&](std::string const& name, void** slot,
                            float const** view_slot) {
      if (!tmp.upload(read_f32(in + "/" + name))) {
        throw std::runtime_error("upload failed: " + name);
      }
      *view_slot = tmp.get();
      *slot = tmp.detach();
    };
    for (int fid = 0; fid < kTemporal; ++fid) {
      upload_named("sensor2keyego_frame_" + std::to_string(fid) + ".bin",
                   &out->buffers.sensor[fid],
                   &out->view.sensor_to_key_ego[fid]);
      upload_named("intrinsics_frame_" + std::to_string(fid) + ".bin",
                   &out->buffers.intrinsics[fid], &out->view.intrinsics[fid]);
      upload_named("post_rots_frame_" + std::to_string(fid) + ".bin",
                   &out->buffers.post_rots[fid], &out->view.post_rots[fid]);
      upload_named("post_trans_frame_" + std::to_string(fid) + ".bin",
                   &out->buffers.post_trans[fid], &out->view.post_trans[fid]);
      upload_named("mlp_input_frame_" + std::to_string(fid) + ".bin",
                   &out->buffers.mlp[fid], &out->view.mlp_input[fid]);
      if (fid < 2) {
        upload_named("curr2adjsensor_frame_" + std::to_string(fid) + ".bin",
                     &out->buffers.curr_to_adj[fid],
                     &out->view.current_to_adj_sensor[fid]);
      }
      if (!tmp.reserve(kImageElems)) {
        if (error) *error = "reserve image buffer failed";
        return false;
      }
      out->view.images[fid] = tmp.get();
      out->buffers.images[fid] = tmp.detach();
    }
    std::string frustum_path = in + "/frustum.bin";
    if (!file_exists(frustum_path) && !shared_dir.empty())
      frustum_path = shared_dir + "/frustum.bin";
    std::string cv_frustum_path = in + "/cv_frustum.bin";
    if (!file_exists(cv_frustum_path) && !shared_dir.empty())
      cv_frustum_path = shared_dir + "/cv_frustum.bin";
    if (!tmp.upload(read_f32(in + "/bda.bin"))) {
      if (error) *error = "upload bda failed";
      return false;
    }
    out->view.bda = tmp.get();
    out->buffers.bda = tmp.detach();
    if (!tmp.upload(read_f32(frustum_path))) {
      if (error) *error = "upload frustum failed";
      return false;
    }
    out->view.frustum = tmp.get();
    out->buffers.frustum = tmp.detach();
    if (!tmp.upload(read_f32(cv_frustum_path))) {
      if (error) *error = "upload cv_frustum failed";
      return false;
    }
    out->view.cv_frustum = tmp.get();
    out->buffers.cv_frustum = tmp.detach();
    return true;
  } catch (std::exception const& ex) {
    if (error) *error = ex.what();
    out->buffers.release();
    out->view = {};
    return false;
  }
}

bool fillImagesFromFrameGroups(std::array<FrameGroup, 3> const& packs,
                               HybridFrameBundle* bundle,
                               std::string* error) {
  if (!bundle) return false;
  for (int fid = 0; fid < kTemporal; ++fid) {
    if (!bundle->view.images[fid] || !packs[fid].complete()) {
      if (error) *error = "missing image buffer or incomplete FrameGroup";
      return false;
    }
  }

  float mean[3]{123.675F, 116.28F, 103.53F};
  float inv_std[3]{1.0F / 58.395F, 1.0F / 57.12F, 1.0F / 57.375F};
  float *d_mean = nullptr, *d_inv_std = nullptr;
  cudaStream_t stream{};
  if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) !=
          cudaSuccess ||
      cudaMalloc(&d_mean, sizeof(mean)) != cudaSuccess ||
      cudaMalloc(&d_inv_std, sizeof(inv_std)) != cudaSuccess ||
      cudaMemcpyAsync(d_mean, mean, sizeof(mean), cudaMemcpyHostToDevice,
                      stream) != cudaSuccess ||
      cudaMemcpyAsync(d_inv_std, inv_std, sizeof(inv_std),
                      cudaMemcpyHostToDevice, stream) != cudaSuccess) {
    if (error) *error = "cuda setup for ROS JPEG preprocess failed";
    return false;
  }

  bool ok = true;
  for (int fid = 0; fid < kTemporal && ok; ++fid) {
    std::array<occudeploy::RgbImage, kCameras> images;
    std::array<std::string, kCameras> errors;
    std::array<std::future<bool>, kCameras> futures;
    for (int cam = 0; cam < kCameras; ++cam) {
      futures[cam] = std::async(std::launch::async, [&, cam] {
        auto const& msg = *packs[fid].images[cam];
        return occudeploy::decode_jpeg_buffer(
            msg.data.data(), msg.data.size(), &images[cam], &errors[cam]);
      });
    }
    for (int cam = 0; cam < kCameras; ++cam) {
      if (!futures[cam].get()) {
        if (error) *error = errors[cam];
        ok = false;
        break;
      }
    }
    if (!ok) break;

    int const width = images.front().width;
    int const height = images.front().height;
    std::vector<unsigned char> packed;
    packed.reserve(static_cast<std::size_t>(kCameras) * width * height * 3);
    for (int cam = 0; cam < kCameras; ++cam) {
      if (images[cam].width != width || images[cam].height != height) {
        if (error) *error = "inconsistent ROS JPEG dimensions";
        ok = false;
        break;
      }
      packed.insert(packed.end(), images[cam].pixels.begin(),
                    images[cam].pixels.end());
    }
    if (!ok) break;

    // post_rots/post_trans already on device; need host copies for inverse.
    std::vector<float> post_rot(static_cast<std::size_t>(kCameras) * 9);
    std::vector<float> post_trans(static_cast<std::size_t>(kCameras) * 3);
    if (cudaMemcpy(post_rot.data(), bundle->view.post_rots[fid],
                   post_rot.size() * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(post_trans.data(), bundle->view.post_trans[fid],
                   post_trans.size() * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
      if (error) *error = "download post_rots/post_trans failed";
      ok = false;
      break;
    }
    std::vector<float> inverse(post_rot.size());
    for (int camera = 0; camera < kCameras; ++camera)
      ok = ok && invert3(post_rot.data() + camera * 9,
                         inverse.data() + camera * 9);
    if (!ok) {
      if (error) *error = "invert post_rots failed";
      break;
    }

    unsigned char* d_rgb = nullptr;
    float *d_inverse = nullptr, *d_post_trans = nullptr;
    float* dest = const_cast<float*>(bundle->view.images[fid]);
    ok = cudaMalloc(&d_rgb, packed.size()) == cudaSuccess &&
         cudaMalloc(&d_inverse, inverse.size() * sizeof(float)) ==
             cudaSuccess &&
         cudaMalloc(&d_post_trans, post_trans.size() * sizeof(float)) ==
             cudaSuccess &&
         cudaMemcpyAsync(d_rgb, packed.data(), packed.size(),
                         cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(d_inverse, inverse.data(),
                         inverse.size() * sizeof(float),
                         cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(d_post_trans, post_trans.data(),
                         post_trans.size() * sizeof(float),
                         cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         occudeploy::launch_image_preprocess(
             d_rgb, kCameras, height, width, d_inverse, d_post_trans, d_mean,
             d_inv_std, kOutH, kOutW, dest, stream) == cudaSuccess;
    if (ok) ok = cudaStreamSynchronize(stream) == cudaSuccess;
    cudaFree(d_rgb);
    cudaFree(d_inverse);
    cudaFree(d_post_trans);
    if (!ok && error) *error = "ROS JPEG image preprocess failed";
  }

  cudaFree(d_mean);
  cudaFree(d_inv_std);
  cudaStreamDestroy(stream);
  return ok;
}

bool argmaxLogitsDevice(float const* logits_device, std::size_t elements,
                        std::vector<uint8_t>* classes_host,
                        std::string* error) {
  if (!logits_device || !classes_host || elements % kClasses != 0) {
    if (error) *error = "invalid logits for argmax";
    return false;
  }
  std::vector<float> host(elements);
  if (cudaMemcpy(host.data(), logits_device, elements * sizeof(float),
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    if (error) *error = "cudaMemcpy logits failed";
    return false;
  }
  std::size_t const voxels = elements / kClasses;
  classes_host->assign(voxels, 0);
  for (std::size_t voxel = 0; voxel < voxels; ++voxel) {
    int best = 0;
    float best_v = host[voxel * kClasses];
    for (int c = 1; c < static_cast<int>(kClasses); ++c) {
      float const v = host[voxel * kClasses + static_cast<std::size_t>(c)];
      if (v > best_v) {
        best_v = v;
        best = c;
      }
    }
    (*classes_host)[voxel] = static_cast<uint8_t>(best);
  }
  return true;
}

}  // namespace occu_deploy_ros
