#include "occudeploy/pipeline.hpp"
#include "occudeploy/jpeg_decode.hpp"
#include "occudeploy/platform.hpp"
#include "occudeploy/tensor_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::vector<float> read_f32(fs::path const& path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream) throw std::runtime_error("cannot read " + path.string());
  std::size_t const bytes = static_cast<std::size_t>(stream.tellg());
  stream.seekg(0);
  std::vector<float> values(bytes / sizeof(float));
  stream.read(reinterpret_cast<char*>(values.data()), bytes);
  return values;
}

class DeviceFloats {
 public:
  DeviceFloats() = default;
  ~DeviceFloats() { cudaFree(ptr_); }
  DeviceFloats(DeviceFloats const&) = delete;
  DeviceFloats& operator=(DeviceFloats const&) = delete;
  bool upload(std::vector<float> const& values) {
    if (!reserve(values.size())) return false;
    return cudaMemcpy(ptr_, values.data(), values.size() * sizeof(float),
                      cudaMemcpyHostToDevice) == cudaSuccess;
  }
  bool reserve(std::size_t elements) {
    if (elements > capacity_) {
      cudaFree(ptr_);
      ptr_ = nullptr;
      if (cudaMalloc(reinterpret_cast<void**>(&ptr_),
                     elements * sizeof(float)) != cudaSuccess)
        return false;
      capacity_ = elements;
    }
    return true;
  }
  float* get() { return ptr_; }

 private:
  float* ptr_{nullptr};
  std::size_t capacity_{0};
};

struct GoldenFrame {
  std::array<DeviceFloats, 3> images;
  std::array<DeviceFloats, 3> sensor;
  std::array<DeviceFloats, 3> intrinsics;
  std::array<DeviceFloats, 3> post_rots;
  std::array<DeviceFloats, 3> post_trans;
  std::array<DeviceFloats, 3> mlp;
  std::array<DeviceFloats, 2> curr_to_adj;
  DeviceFloats bda;
  DeviceFloats frustum;
  DeviceFloats cv_frustum;
  std::vector<float> logits_ref;
  occudeploy::PreparedOccInput view;

  bool load(fs::path const& frame, fs::path const& shared = {},
            bool require_logits = true) {
    fs::path const in = frame / "inputs";
    for (int fid = 0; fid < 3; ++fid) {
      fs::path const image_path =
          in / ("images_frame_" + std::to_string(fid) + ".bin");
      if (fs::exists(image_path)) {
        if (!images[fid].upload(read_f32(image_path))) return false;
      } else if (!images[fid].reserve(6ULL * 3 * 384 * 704)) {
        return false;
      }
      if (!sensor[fid].upload(read_f32(
              in / ("sensor2keyego_frame_" + std::to_string(fid) + ".bin"))) ||
          !intrinsics[fid].upload(read_f32(
              in / ("intrinsics_frame_" + std::to_string(fid) + ".bin"))) ||
          !post_rots[fid].upload(read_f32(
              in / ("post_rots_frame_" + std::to_string(fid) + ".bin"))) ||
          !post_trans[fid].upload(read_f32(
              in / ("post_trans_frame_" + std::to_string(fid) + ".bin"))) ||
          !mlp[fid].upload(read_f32(
              in / ("mlp_input_frame_" + std::to_string(fid) + ".bin"))))
        return false;
      view.images[fid] = images[fid].get();
      view.sensor_to_key_ego[fid] = sensor[fid].get();
      view.intrinsics[fid] = intrinsics[fid].get();
      view.post_rots[fid] = post_rots[fid].get();
      view.post_trans[fid] = post_trans[fid].get();
      view.mlp_input[fid] = mlp[fid].get();
      if (fid < 2) {
        if (!curr_to_adj[fid].upload(read_f32(
                in / ("curr2adjsensor_frame_" + std::to_string(fid) +
                      ".bin"))))
          return false;
        view.current_to_adj_sensor[fid] = curr_to_adj[fid].get();
      }
    }
    fs::path const frustum_path = fs::exists(in / "frustum.bin")
                                       ? in / "frustum.bin"
                                       : shared / "frustum.bin";
    fs::path const cv_frustum_path = fs::exists(in / "cv_frustum.bin")
                                          ? in / "cv_frustum.bin"
                                          : shared / "cv_frustum.bin";
    if (!bda.upload(read_f32(in / "bda.bin")) ||
        !frustum.upload(read_f32(frustum_path)) ||
        !cv_frustum.upload(read_f32(cv_frustum_path)))
      return false;
    view.bda = bda.get();
    view.frustum = frustum.get();
    view.cv_frustum = cv_frustum.get();
    fs::path const logits_path = frame / "occ_logits_torch.bin";
    logits_ref =
        fs::exists(logits_path) ? read_f32(logits_path) : std::vector<float>{};
    if (require_logits && logits_ref.empty()) return false;
    return true;
  }
};

double percentile(std::vector<float> values, double q) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  double const pos = q * (values.size() - 1);
  auto const lo = static_cast<std::size_t>(std::floor(pos));
  auto const hi = static_cast<std::size_t>(std::ceil(pos));
  return values[lo] + (values[hi] - values[lo]) * (pos - lo);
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

std::vector<std::string> read_lines(fs::path const& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("cannot read " + path.string());
  std::vector<std::string> lines;
  for (std::string line; std::getline(stream, line);)
    if (!line.empty()) lines.push_back(line);
  return lines;
}

std::array<std::vector<unsigned char>, 3> decode_frames(
    std::vector<std::string> const& paths, int* width, int* height) {
  if (paths.size() != 18) throw std::runtime_error("expected 18 JPEG paths");
  std::array<occudeploy::RgbImage, 18> images;
  std::array<std::string, 18> errors;
  std::array<std::future<bool>, 18> futures;
  for (std::size_t index = 0; index < paths.size(); ++index) {
    futures[index] = std::async(std::launch::async, [&, index] {
      return occudeploy::decode_jpeg(paths[index], &images[index],
                                     &errors[index]);
    });
  }
  for (std::size_t index = 0; index < paths.size(); ++index)
    if (!futures[index].get()) throw std::runtime_error(errors[index]);
  *width = images.front().width;
  *height = images.front().height;
  std::array<std::vector<unsigned char>, 3> frames;
  for (int fid = 0; fid < 3; ++fid) {
    for (int cam = 0; cam < 6; ++cam) {
      auto const& image = images[fid * 6 + cam];
      if (image.width != *width || image.height != *height)
        throw std::runtime_error("inconsistent JPEG dimensions");
      frames[fid].insert(frames[fid].end(), image.pixels.begin(),
                         image.pixels.end());
    }
  }
  return frames;
}

bool prepare_compact_images(fs::path const& frame, GoldenFrame* input) {
  auto jpeg_paths = read_lines(frame / "inputs/jpeg_paths.txt");
  int width = 0, height = 0;
  auto decoded = decode_frames(jpeg_paths, &width, &height);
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
                      cudaMemcpyHostToDevice, stream) != cudaSuccess)
    return false;
  bool ok = true;
  for (int fid = 0; fid < 3 && ok; ++fid) {
    auto post_rot = read_f32(
        frame / "inputs" /
        ("post_rots_frame_" + std::to_string(fid) + ".bin"));
    auto post_trans = read_f32(
        frame / "inputs" /
        ("post_trans_frame_" + std::to_string(fid) + ".bin"));
    std::vector<float> inverse(post_rot.size());
    for (int camera = 0; camera < 6; ++camera)
      ok = ok && invert3(post_rot.data() + camera * 9,
                         inverse.data() + camera * 9);
    unsigned char* d_rgb = nullptr;
    float *d_inverse = nullptr, *d_post_trans = nullptr;
    ok = ok && cudaMalloc(&d_rgb, decoded[fid].size()) == cudaSuccess &&
         cudaMalloc(&d_inverse, inverse.size() * sizeof(float)) ==
             cudaSuccess &&
         cudaMalloc(&d_post_trans, post_trans.size() * sizeof(float)) ==
             cudaSuccess &&
         cudaMemcpyAsync(d_rgb, decoded[fid].data(), decoded[fid].size(),
                         cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(d_inverse, inverse.data(),
                         inverse.size() * sizeof(float),
                         cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         cudaMemcpyAsync(d_post_trans, post_trans.data(),
                         post_trans.size() * sizeof(float),
                         cudaMemcpyHostToDevice, stream) == cudaSuccess &&
         occudeploy::launch_image_preprocess(
             d_rgb, 6, height, width, d_inverse, d_post_trans, d_mean,
             d_inv_std, 384, 704, input->images[fid].get(), stream) ==
             cudaSuccess;
    if (ok) ok = cudaStreamSynchronize(stream) == cudaSuccess;
    cudaFree(d_rgb);
    cudaFree(d_inverse);
    cudaFree(d_post_trans);
  }
  cudaFree(d_mean);
  cudaFree(d_inv_std);
  cudaStreamDestroy(stream);
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    fs::path dump = "export/hybrid_io";
    std::string engines = "export/engines";
    std::string plugin =
        "build/x86-release/plugins/voxel_pool_v3/"
        "libvoxel_pool_v3_plugin.so";
    fs::path json_path = "evidence/M5/cpp_e2e.json";
    fs::path prediction_dir;
    int max_frames = 8, start_frame = 0, benchmark_iterations = 20;
    int soak_seconds = 0, input_iterations = 3;
    double max_abs_tolerance = 0.1, agreement_tolerance = 0.998;
    bool prediction_only = false;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      auto value = [&]() -> std::string {
        if (++i >= argc) throw std::runtime_error("missing argument value");
        return argv[i];
      };
      if (arg == "--dump-dir") dump = value();
      else if (arg == "--engines-dir") engines = value();
      else if (arg == "--plugin") plugin = value();
      else if (arg == "--json") json_path = value();
      else if (arg == "--pred-dir") prediction_dir = value();
      else if (arg == "--frames") max_frames = std::stoi(value());
      else if (arg == "--start-frame") start_frame = std::stoi(value());
      else if (arg == "--iterations")
        benchmark_iterations = std::stoi(value());
      else if (arg == "--soak-seconds")
        soak_seconds = std::stoi(value());
      else if (arg == "--input-iterations")
        input_iterations = std::stoi(value());
      else if (arg == "--max-abs-tol")
        max_abs_tolerance = std::stod(value());
      else if (arg == "--agreement-tol")
        agreement_tolerance = std::stod(value());
      else if (arg == "--prediction-only")
        prediction_only = true;
      else
        throw std::runtime_error("unknown argument " + arg);
    }
    occudeploy::OccPipelineOptions options;
    options.engines_dir = engines;
    options.plugin_library = plugin;
    options.allocate_buffers = false;
    options.require_voxel_pool = true;
    options.require_full_pipeline = true;
    occudeploy::OccPipeline pipeline;
    if (!pipeline.load(options))
      throw std::runtime_error("full pipeline load failed: " +
                               pipeline.status_summary());

    std::vector<fs::path> frame_paths;
    for (auto const& entry : fs::directory_iterator(dump))
      if (entry.is_directory() &&
          entry.path().filename().string().rfind("frame_", 0) == 0)
        frame_paths.push_back(entry.path());
    std::sort(frame_paths.begin(), frame_paths.end());
    if (start_frame > 0) {
      if (start_frame >= static_cast<int>(frame_paths.size()))
        throw std::runtime_error("start frame exceeds golden set");
      frame_paths.erase(frame_paths.begin(),
                        frame_paths.begin() + start_frame);
    }
    if (static_cast<int>(frame_paths.size()) > max_frames)
      frame_paths.resize(max_frames);
    if (frame_paths.empty()) throw std::runtime_error("no golden frames");
    if (!prediction_dir.empty()) fs::create_directories(prediction_dir);

    double global_max = 0.0, agreement_sum = 0.0, agreement_min = 1.0;
    std::size_t compared = 0;
    std::vector<float> latencies, stream_latencies;
    for (std::size_t frame_index = 0; frame_index < frame_paths.size();
         ++frame_index) {
      GoldenFrame frame;
      if (!frame.load(frame_paths[frame_index], dump / "shared",
                      !prediction_only))
        throw std::runtime_error("golden upload failed");
      if (!fs::exists(frame_paths[frame_index] / "inputs/images_frame_0.bin") &&
          !prepare_compact_images(frame_paths[frame_index], &frame))
        throw std::runtime_error("compact JPEG preprocess failed");
      occudeploy::OccOutput output;
      auto const stream_begin = std::chrono::steady_clock::now();
      if (!pipeline.infer(frame.view, &output) ||
          cudaDeviceSynchronize() != cudaSuccess)
        throw std::runtime_error("inference failed");
      stream_latencies.push_back(
          std::chrono::duration<float, std::milli>(
              std::chrono::steady_clock::now() - stream_begin).count());
      std::vector<float> got(output.logits_elements);
      cudaMemcpy(got.data(), output.logits,
                 got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      for (float const value : got) {
        if (!std::isfinite(value))
          throw std::runtime_error("non-finite occupancy logits");
      }
      if (!prediction_only && got.size() != frame.logits_ref.size())
        throw std::runtime_error("logits size mismatch");
      std::size_t const classes = 18;
      std::size_t agree = 0, voxels = got.size() / classes;
      std::vector<unsigned char> prediction(voxels);
      double frame_max = 0.0;
      for (std::size_t voxel = 0; voxel < voxels; ++voxel) {
        int got_class = 0, ref_class = 0;
        for (int c = 0; c < static_cast<int>(classes); ++c) {
          std::size_t const index = voxel * classes + c;
          if (!prediction_only) {
            double const difference =
                std::abs(static_cast<double>(got[index]) -
                         frame.logits_ref[index]);
            frame_max = std::max(frame_max, difference);
            global_max = std::max(global_max, difference);
          }
          if (got[index] > got[voxel * classes + got_class]) got_class = c;
          if (!prediction_only && frame.logits_ref[index] >
              frame.logits_ref[voxel * classes + ref_class])
            ref_class = c;
        }
        prediction[voxel] = static_cast<unsigned char>(got_class);
        if (!prediction_only) agree += got_class == ref_class;
      }
      if (!prediction_dir.empty()) {
        fs::path prediction_name =
            frame_paths[frame_index].filename().string() + ".bin";
        fs::path const token_path = frame_paths[frame_index] / "token.txt";
        if (fs::exists(token_path)) {
          auto tokens = read_lines(token_path);
          if (!tokens.empty()) prediction_name = tokens.front() + ".bin";
        }
        fs::path const prediction_path = prediction_dir / prediction_name;
        std::ofstream prediction_stream(prediction_path, std::ios::binary);
        if (!prediction_stream)
          throw std::runtime_error("cannot write " +
                                   prediction_path.string());
        prediction_stream.write(
            reinterpret_cast<char const*>(prediction.data()),
            static_cast<std::streamsize>(prediction.size()));
      }
      double const agreement =
          prediction_only ? 1.0 : static_cast<double>(agree) / voxels;
      if (!prediction_only) {
        agreement_sum += agreement;
        agreement_min = std::min(agreement_min, agreement);
      }
      ++compared;

      if (frame_index == 0) {
        cudaStream_t benchmark_stream{};
        if (cudaStreamCreateWithFlags(&benchmark_stream,
                                      cudaStreamNonBlocking) != cudaSuccess)
          throw std::runtime_error("benchmark stream create failed");
        for (int warmup = 0; warmup < 3; ++warmup)
          if (!pipeline.infer(frame.view, &output, benchmark_stream))
            throw std::runtime_error("warmup failed");
        for (int iteration = 0; iteration < benchmark_iterations;
             ++iteration) {
          cudaEvent_t begin, end;
          cudaEventCreate(&begin);
          cudaEventCreate(&end);
          cudaEventRecord(begin, benchmark_stream);
          if (!pipeline.infer(frame.view, &output, benchmark_stream))
            throw std::runtime_error("benchmark inference failed");
          cudaEventRecord(end, benchmark_stream);
          cudaEventSynchronize(end);
          float elapsed = 0;
          cudaEventElapsedTime(&elapsed, begin, end);
          latencies.push_back(elapsed);
          cudaEventDestroy(begin);
          cudaEventDestroy(end);
        }
        cudaStreamDestroy(benchmark_stream);
      }
      std::cout << "[frame " << frame_index << "] max_abs=" << global_max
                << " frame_max_abs=" << frame_max
                << " agreement=" << agreement
                << (prediction_only ? " (agreement skipped; not a precision pass)"
                                    : "")
                << '\n';
    }

    // Single-timer L1/L2 measurements on the first accepted frame.
    GoldenFrame input_frame;
    if (!input_frame.load(frame_paths.front(), dump / "shared",
                          !prediction_only))
      throw std::runtime_error("input benchmark golden upload failed");
    auto jpeg_paths =
        read_lines(frame_paths.front() / "inputs/jpeg_paths.txt");
    int jpeg_width = 0, jpeg_height = 0;
    auto decoded_frames =
        decode_frames(jpeg_paths, &jpeg_width, &jpeg_height);
    std::array<unsigned char*, 3> d_rgb{};
    std::array<float*, 3> d_inverse{};
    std::array<float*, 3> d_post_trans{};
    for (int fid = 0; fid < 3; ++fid) {
      auto post_rot = read_f32(
          frame_paths.front() / "inputs" /
          ("post_rots_frame_" + std::to_string(fid) + ".bin"));
      auto post_trans = read_f32(
          frame_paths.front() / "inputs" /
          ("post_trans_frame_" + std::to_string(fid) + ".bin"));
      std::vector<float> inverse(post_rot.size());
      for (int cam = 0; cam < 6; ++cam)
        if (!invert3(post_rot.data() + cam * 9,
                     inverse.data() + cam * 9))
          throw std::runtime_error("post inverse failed");
      cudaMalloc(&d_rgb[fid], decoded_frames[fid].size());
      cudaMalloc(&d_inverse[fid], inverse.size() * sizeof(float));
      cudaMalloc(&d_post_trans[fid], post_trans.size() * sizeof(float));
      cudaMemcpy(d_inverse[fid], inverse.data(), inverse.size() * sizeof(float),
                 cudaMemcpyHostToDevice);
      cudaMemcpy(d_post_trans[fid], post_trans.data(),
                 post_trans.size() * sizeof(float), cudaMemcpyHostToDevice);
    }
    float *d_mean = nullptr, *d_inv_std = nullptr;
    cudaMalloc(&d_mean, 3 * sizeof(float));
    cudaMalloc(&d_inv_std, 3 * sizeof(float));
    float mean[3]{123.675F, 116.28F, 103.53F};
    float inv_std[3]{1.0F / 58.395F, 1.0F / 57.12F,
                     1.0F / 57.375F};
    cudaMemcpy(d_mean, mean, sizeof(mean), cudaMemcpyHostToDevice);
    cudaMemcpy(d_inv_std, inv_std, sizeof(inv_std), cudaMemcpyHostToDevice);
    cudaStream_t input_stream{};
    cudaStreamCreate(&input_stream);
    auto upload_preprocess_infer =
        [&](std::array<std::vector<unsigned char>, 3> const& decoded) {
          for (int fid = 0; fid < 3; ++fid) {
            cudaMemcpyAsync(d_rgb[fid], decoded[fid].data(),
                            decoded[fid].size(), cudaMemcpyHostToDevice,
                            input_stream);
            if (occudeploy::launch_image_preprocess(
                    d_rgb[fid], 6, jpeg_height, jpeg_width, d_inverse[fid],
                    d_post_trans[fid], d_mean, d_inv_std, 384, 704,
                    input_frame.images[fid].get(), input_stream) !=
                cudaSuccess)
              throw std::runtime_error("GPU image preprocess failed");
          }
          occudeploy::OccOutput output;
          if (!pipeline.infer(input_frame.view, &output, input_stream) ||
              cudaStreamSynchronize(input_stream) != cudaSuccess)
            throw std::runtime_error("input benchmark inference failed");
        };
    std::vector<float> l1_latencies, l2_latencies;
    for (int iteration = 0; iteration < input_iterations; ++iteration) {
      auto begin = std::chrono::steady_clock::now();
      upload_preprocess_infer(decoded_frames);
      l1_latencies.push_back(
          std::chrono::duration<float, std::milli>(
              std::chrono::steady_clock::now() - begin)
              .count());
    }
    for (int iteration = 0; iteration < input_iterations; ++iteration) {
      auto begin = std::chrono::steady_clock::now();
      int width = 0, height = 0;
      auto decoded = decode_frames(jpeg_paths, &width, &height);
      upload_preprocess_infer(decoded);
      l2_latencies.push_back(
          std::chrono::duration<float, std::milli>(
              std::chrono::steady_clock::now() - begin)
              .count());
    }
    cudaStreamDestroy(input_stream);
    for (int fid = 0; fid < 3; ++fid) {
      cudaFree(d_rgb[fid]);
      cudaFree(d_inverse[fid]);
      cudaFree(d_post_trans[fid]);
    }
    cudaFree(d_mean);
    cudaFree(d_inv_std);

    double const agreement_mean =
        prediction_only ? 1.0 : agreement_sum / compared;
    bool pass = prediction_only ||
                (global_max <= max_abs_tolerance &&
                 agreement_mean >= agreement_tolerance &&
                 agreement_min >= agreement_tolerance);
    std::vector<float> soak_latencies;
    std::size_t memory_free_before = 0, memory_free_after = 0, memory_total = 0;
    if (soak_seconds > 0) {
      GoldenFrame soak_frame;
      if (!soak_frame.load(frame_paths.front(), dump / "shared",
                           !prediction_only))
        throw std::runtime_error("soak golden upload failed");
      if (!fs::exists(frame_paths.front() / "inputs/images_frame_0.bin") &&
          !prepare_compact_images(frame_paths.front(), &soak_frame))
        throw std::runtime_error("soak compact JPEG preprocess failed");
      for (int warmup = 0; warmup < 100; ++warmup) {
        occudeploy::OccOutput soak_output;
        if (!pipeline.infer(soak_frame.view, &soak_output) ||
            cudaDeviceSynchronize() != cudaSuccess)
          throw std::runtime_error("soak warmup failed");
      }
      cudaMemGetInfo(&memory_free_before, &memory_total);
      auto const deadline = std::chrono::steady_clock::now() +
                            std::chrono::seconds(soak_seconds);
      while (std::chrono::steady_clock::now() < deadline) {
        auto const begin = std::chrono::steady_clock::now();
        occudeploy::OccOutput soak_output;
        if (!pipeline.infer(soak_frame.view, &soak_output) ||
            cudaDeviceSynchronize() != cudaSuccess)
          throw std::runtime_error("soak inference failed");
        soak_latencies.push_back(
            std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - begin)
                .count());
      }
      cudaMemGetInfo(&memory_free_after, &memory_total);
    }
    double soak_first_p99 = 0.0, soak_last_p99 = 0.0, soak_drift = 0.0;
    if (soak_latencies.size() >= 2) {
      auto const midpoint = soak_latencies.begin() + soak_latencies.size() / 2;
      soak_first_p99 = percentile(
          std::vector<float>(soak_latencies.begin(), midpoint), 0.99);
      soak_last_p99 = percentile(
          std::vector<float>(midpoint, soak_latencies.end()), 0.99);
      soak_drift = (soak_last_p99 - soak_first_p99) /
                   std::max(soak_first_p99, 1e-9);
      pass = pass && std::abs(soak_drift) < 0.10 &&
             memory_free_after + (1 << 20) >= memory_free_before;
    }
    fs::create_directories(json_path.parent_path());
    auto const platform = occudeploy::query_platform();
    std::ofstream report(json_path);
    report << "{\n"
           << "  \"e2e_occupancy_full_cpp\": "
           << (pass ? "true" : "false") << ",\n"
           << "  \"frames\": " << compared << ",\n"
           << "  \"hardware\": " << occudeploy::platform_json(platform)
           << ",\n"
           << "  \"logits_max_abs\": " << global_max << ",\n"
           << "  \"argmax_agreement_mean\": " << agreement_mean << ",\n"
           << "  \"argmax_agreement_min\": " << agreement_min << ",\n"
           << "  \"max_abs_tolerance\": " << max_abs_tolerance << ",\n"
           << "  \"agreement_tolerance\": " << agreement_tolerance << ",\n"
           << "  \"prediction_dir\": \"" << prediction_dir.string()
           << "\",\n"
           << "  \"prediction_only\": "
           << (prediction_only ? "true" : "false") << ",\n"
           << "  \"l0_ms\": {\"p50\": " << percentile(latencies, 0.50)
           << ", \"p95\": " << percentile(latencies, 0.95)
           << ", \"p99\": " << percentile(latencies, 0.99) << "},\n"
           << "  \"stream_l0_ms\": {\"p50\": "
           << percentile(stream_latencies, 0.50)
           << ", \"p95\": " << percentile(stream_latencies, 0.95)
           << ", \"p99\": " << percentile(stream_latencies, 0.99)
           << ", \"samples\": " << stream_latencies.size() << "},\n"
           << "  \"l1_ms\": {\"p50\": " << percentile(l1_latencies, 0.50)
           << ", \"p95\": " << percentile(l1_latencies, 0.95)
           << ", \"p99\": " << percentile(l1_latencies, 0.99) << "},\n"
           << "  \"l2_ms\": {\"p50\": " << percentile(l2_latencies, 0.50)
           << ", \"p95\": " << percentile(l2_latencies, 0.95)
           << ", \"p99\": " << percentile(l2_latencies, 0.99) << "},\n"
           << "  \"soak\": {\"seconds\": " << soak_seconds
           << ", \"warmup_iterations\": " << (soak_seconds > 0 ? 100 : 0)
           << ", \"iterations\": " << soak_latencies.size()
           << ", \"p99_ms\": " << percentile(soak_latencies, 0.99)
           << ", \"first_p99_ms\": " << soak_first_p99
           << ", \"last_p99_ms\": " << soak_last_p99
           << ", \"p99_drift_ratio\": " << soak_drift
           << ", \"free_memory_before\": " << memory_free_before
           << ", \"free_memory_after\": " << memory_free_after << "},\n"
           << "  \"pass\": " << (pass ? "true" : "false") << "\n"
           << "}\n";
    std::cout << "CPP_E2E_" << (pass ? "PASS" : "FAIL") << ' '
              << json_path << '\n';
    return pass ? 0 : 1;
  } catch (std::exception const& error) {
    std::cerr << "CPP_E2E_ERROR: " << error.what() << '\n';
    return 1;
  }
}
