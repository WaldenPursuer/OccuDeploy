// occu_bench_runtime — M5 分段 engine 延迟基准。
//
// L0 = 纯 enqueueV3 GPU 时间（CUDA event，输入已在 device）
// L1 = H2D + enqueueV3 + D2H（CUDA event）
//
// 不声称完整 Occ 端到端：DepthNet 仍在 host 时仅报告可用段。
// VoxelPool 段需 --plugin 指向 libvoxel_pool_v3_plugin.so，并用匹配 (P,I)
// 的真实几何输入（--input-dir）。
//
// 用法：
//   occu_bench_runtime [--engines-dir DIR] [--warmup N] [--iters N]
//                      [--json PATH] [--seed S] [--input-dir DIR]
//                      [--plugin PATH] [--voxel-pool-engine NAME]
//                      [--no-backbone] [--no-bev]

#include "occudeploy/engine_runner.hpp"
#include "occudeploy/pipeline.hpp"
#include "occudeploy/platform.hpp"

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

#define CUDA_CHECK(expr)                                                   \
  do {                                                                     \
    cudaError_t status_ = (expr);                                          \
    if (status_ != cudaSuccess) {                                          \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                 \
                   cudaGetErrorName(status_), __FILE__, __LINE__,          \
                   cudaGetErrorString(status_));                           \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

double percentile(std::vector<double> v, double q) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  double const idx = q * (static_cast<double>(v.size()) - 1.0);
  std::size_t const lo = static_cast<std::size_t>(idx);
  std::size_t const hi = std::min(lo + 1, v.size() - 1);
  double const w = idx - static_cast<double>(lo);
  return v[lo] * (1.0 - w) + v[hi] * w;
}

std::string shape_str(nvinfer1::Dims const& d) {
  std::string s = "[";
  for (int i = 0; i < d.nbDims; ++i) {
    if (i) s += ",";
    s += std::to_string(d.d[i]);
  }
  s += "]";
  return s;
}

std::string dtype_str(nvinfer1::DataType dt) {
  using nvinfer1::DataType;
  switch (dt) {
    case DataType::kFLOAT:
      return "fp32";
    case DataType::kHALF:
      return "fp16";
    case DataType::kINT8:
      return "int8";
    case DataType::kINT32:
      return "int32";
    case DataType::kBOOL:
      return "bool";
    case DataType::kUINT8:
      return "uint8";
    case DataType::kINT64:
      return "int64";
    default:
      return "other";
  }
}

bool load_or_random(std::string const& input_dir, std::string const& name,
                    std::size_t bytes, std::uint32_t seed,
                    std::vector<std::uint8_t>& host) {
  host.resize(bytes);
  if (!input_dir.empty()) {
    fs::path p = fs::path(input_dir) / (name + ".bin");
    if (fs::exists(p)) {
      std::ifstream f(p, std::ios::binary);
      f.read(reinterpret_cast<char*>(host.data()),
             static_cast<std::streamsize>(bytes));
      if (!f) {
        std::fprintf(stderr, "failed reading %s\n", p.string().c_str());
        return false;
      }
      return true;
    }
  }
  std::mt19937 rng(seed ^
                   static_cast<std::uint32_t>(
                       std::hash<std::string>{}(name)));
  // Fill as float32 when divisible; otherwise raw bytes.
  if (bytes % 4 == 0) {
    std::normal_distribution<float> dist(0.f, 1.f);
    float* fp = reinterpret_cast<float*>(host.data());
    std::size_t const n = bytes / 4;
    for (std::size_t i = 0; i < n; ++i) fp[i] = dist(rng);
  } else {
    std::uniform_int_distribution<int> dist(0, 255);
    for (std::size_t i = 0; i < bytes; ++i)
      host[i] = static_cast<std::uint8_t>(dist(rng));
  }
  return true;
}

struct LatencyStats {
  double p50{0}, p95{0}, p99{0}, mean{0};
};

LatencyStats summarize(std::vector<double> const& ms) {
  LatencyStats s;
  if (ms.empty()) return s;
  double sum = 0;
  for (double x : ms) sum += x;
  s.mean = sum / static_cast<double>(ms.size());
  s.p50 = percentile(ms, 0.50);
  s.p95 = percentile(ms, 0.95);
  s.p99 = percentile(ms, 0.99);
  return s;
}

struct SegmentResult {
  std::string name;
  std::string engine_path;
  std::vector<occudeploy::TensorInfo> tensors;
  LatencyStats l0;
  LatencyStats l1;
  int warmup{0};
  int iters{0};
};

SegmentResult bench_segment(occudeploy::EngineRunner& runner,
                            std::string const& seg_name,
                            std::string const& input_dir, std::uint32_t seed,
                            int warmup, int iters, cudaStream_t stream) {
  SegmentResult r;
  r.name = seg_name;
  r.engine_path = runner.path();
  r.tensors = runner.tensors();
  r.warmup = warmup;
  r.iters = iters;

  // Host mirrors for inputs/outputs.
  std::vector<std::vector<std::uint8_t>> host_in;
  std::vector<std::vector<std::uint8_t>> host_out;
  std::vector<occudeploy::TensorInfo const*> inputs;
  std::vector<occudeploy::TensorInfo const*> outputs;

  for (auto const& t : runner.tensors()) {
    if (t.mode == nvinfer1::TensorIOMode::kINPUT) {
      inputs.push_back(&t);
      host_in.emplace_back();
      if (!load_or_random(input_dir, t.name, t.bytes, seed, host_in.back())) {
        std::exit(1);
      }
    } else if (t.mode == nvinfer1::TensorIOMode::kOUTPUT) {
      outputs.push_back(&t);
      host_out.emplace_back(t.bytes);
    }
  }

  // Upload inputs once for L0 path.
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    CUDA_CHECK(cudaMemcpyAsync(runner.device_ptr(inputs[i]->name),
                               host_in[i].data(), inputs[i]->bytes,
                               cudaMemcpyHostToDevice, stream));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  if (!runner.bind_device_buffers()) {
    std::fprintf(stderr, "bind failed for %s\n", seg_name.c_str());
    std::exit(1);
  }

  cudaEvent_t ev_start{}, ev_stop{};
  CUDA_CHECK(cudaEventCreate(&ev_start));
  CUDA_CHECK(cudaEventCreate(&ev_stop));

  auto time_ms = [&](cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return static_cast<double>(ms);
  };

  // Warmup both paths.
  for (int i = 0; i < warmup; ++i) {
    if (!runner.enqueue(stream)) {
      std::fprintf(stderr, "enqueueV3 failed (warmup) %s\n", seg_name.c_str());
      std::exit(1);
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<double> l0_ms;
  l0_ms.reserve(static_cast<std::size_t>(iters));
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaEventRecord(ev_start, stream));
    if (!runner.enqueue(stream)) {
      std::fprintf(stderr, "enqueueV3 failed (L0) %s\n", seg_name.c_str());
      std::exit(1);
    }
    CUDA_CHECK(cudaEventRecord(ev_stop, stream));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    l0_ms.push_back(time_ms(ev_start, ev_stop));
  }
  r.l0 = summarize(l0_ms);

  std::vector<double> l1_ms;
  l1_ms.reserve(static_cast<std::size_t>(iters));
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaEventRecord(ev_start, stream));
    for (std::size_t j = 0; j < inputs.size(); ++j) {
      CUDA_CHECK(cudaMemcpyAsync(runner.device_ptr(inputs[j]->name),
                                 host_in[j].data(), inputs[j]->bytes,
                                 cudaMemcpyHostToDevice, stream));
    }
    if (!runner.enqueue(stream)) {
      std::fprintf(stderr, "enqueueV3 failed (L1) %s\n", seg_name.c_str());
      std::exit(1);
    }
    for (std::size_t j = 0; j < outputs.size(); ++j) {
      CUDA_CHECK(cudaMemcpyAsync(host_out[j].data(),
                                 runner.device_ptr(outputs[j]->name),
                                 outputs[j]->bytes, cudaMemcpyDeviceToHost,
                                 stream));
    }
    CUDA_CHECK(cudaEventRecord(ev_stop, stream));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    l1_ms.push_back(time_ms(ev_start, ev_stop));
  }
  r.l1 = summarize(l1_ms);

  CUDA_CHECK(cudaEventDestroy(ev_start));
  CUDA_CHECK(cudaEventDestroy(ev_stop));
  return r;
}

void append_stats_json(std::string& json, char const* key,
                       LatencyStats const& s) {
  json += "    \"";
  json += key;
  json += "\": {\"p50_ms\": ";
  json += std::to_string(s.p50);
  json += ", \"p95_ms\": ";
  json += std::to_string(s.p95);
  json += ", \"p99_ms\": ";
  json += std::to_string(s.p99);
  json += ", \"mean_ms\": ";
  json += std::to_string(s.mean);
  json += "}";
}

std::string to_json(std::vector<SegmentResult> const& segs,
                    occudeploy::PlatformInfo const& platform,
                    std::string const& note) {
  std::string json = "{\n";
  json += "  \"milestone\": \"M5\",\n";
  json += "  \"device\": \"" + platform.gpu + "\",\n";
  json += "  \"sm\": \"" + std::to_string(platform.compute_major) +
          std::to_string(platform.compute_minor) + "\",\n";
  json += "  \"hardware\": " + occudeploy::platform_json(platform) + ",\n";
  json +=
      "  \"latency_defs\": {\n"
      "    \"L0\": \"pure enqueueV3 GPU time (CUDA events; inputs on device)\",\n"
      "    \"L1\": \"H2D + enqueueV3 + D2H (CUDA events)\"\n"
      "  },\n";
  json += "  \"e2e_occupancy\": false,\n";
  json += "  \"note\": \"" + note + "\",\n";
  json += "  \"segments\": [\n";
  for (std::size_t i = 0; i < segs.size(); ++i) {
    auto const& s = segs[i];
    json += "  {\n";
    json += "    \"name\": \"" + s.name + "\",\n";
    json += "    \"engine\": \"" + s.engine_path + "\",\n";
    json += "    \"warmup\": " + std::to_string(s.warmup) + ",\n";
    json += "    \"iters\": " + std::to_string(s.iters) + ",\n";
    json += "    \"tensors\": [\n";
    for (std::size_t t = 0; t < s.tensors.size(); ++t) {
      auto const& ti = s.tensors[t];
      char const* mode =
          ti.mode == nvinfer1::TensorIOMode::kINPUT
              ? "input"
              : (ti.mode == nvinfer1::TensorIOMode::kOUTPUT ? "output"
                                                           : "none");
      json += "      {\"name\": \"" + ti.name + "\", \"mode\": \"" + mode +
              "\", \"dtype\": \"" + dtype_str(ti.dtype) +
              "\", \"shape\": \"" + shape_str(ti.shape) +
              "\", \"bytes\": " + std::to_string(ti.bytes) + "}";
      json += (t + 1 < s.tensors.size()) ? ",\n" : "\n";
    }
    json += "    ],\n";
    append_stats_json(json, "L0", s.l0);
    json += ",\n";
    append_stats_json(json, "L1", s.l1);
    json += "\n  }";
    json += (i + 1 < segs.size()) ? ",\n" : "\n";
  }
  json += "  ]\n}\n";
  return json;
}

}  // namespace

int main(int argc, char** argv) {
  std::string engines_dir = "export/engines";
  std::string json_path;
  std::string input_dir;
  std::string plugin_path;
  std::string voxel_pool_engine = "voxel_pool_hybrid_fp32.engine";
  int warmup = 50;
  int iters = 200;
  std::uint32_t seed = 20260805;
  bool enable_backbone = true;
  bool enable_depthnet = true;
  bool enable_voxel = true;
  bool enable_preprocess = true;
  bool enable_bev = true;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--engines-dir" && i + 1 < argc)
      engines_dir = argv[++i];
    else if (a == "--json" && i + 1 < argc)
      json_path = argv[++i];
    else if (a == "--input-dir" && i + 1 < argc)
      input_dir = argv[++i];
    else if (a == "--plugin" && i + 1 < argc)
      plugin_path = argv[++i];
    else if (a == "--voxel-pool-engine" && i + 1 < argc)
      voxel_pool_engine = argv[++i];
    else if (a == "--no-backbone")
      enable_backbone = false;
    else if (a == "--no-depthnet")
      enable_depthnet = false;
    else if (a == "--no-voxel-pool")
      enable_voxel = false;
    else if (a == "--no-preprocess")
      enable_preprocess = false;
    else if (a == "--no-bev")
      enable_bev = false;
    else if (a == "--warmup" && i + 1 < argc)
      warmup = std::atoi(argv[++i]);
    else if (a == "--iters" && i + 1 < argc)
      iters = std::atoi(argv[++i]);
    else if (a == "--seed" && i + 1 < argc)
      seed = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    else if (a == "-h" || a == "--help") {
      std::printf(
          "usage: occu_bench_runtime [--engines-dir DIR] [--warmup N] "
          "[--iters N] [--json PATH] [--seed S] [--input-dir DIR] "
          "[--plugin PATH] [--voxel-pool-engine NAME] "
          "[--no-backbone] [--no-depthnet] [--no-voxel-pool] "
          "[--no-preprocess] [--no-bev]\n");
      return 0;
    }
  }

  if (!plugin_path.empty()) {
    void* handle = dlopen(plugin_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!handle) {
      std::fprintf(stderr, "dlopen plugin failed: %s\n%s\n",
                   plugin_path.c_str(), dlerror());
      return 1;
    }
    std::fprintf(stderr, "[bench] loaded plugin %s\n", plugin_path.c_str());
  }

  auto const platform = occudeploy::query_platform();
  std::printf("device=%s sm_%d%d jetson=%s\n", platform.gpu.c_str(),
              platform.compute_major, platform.compute_minor,
              platform.is_jetson ? "true" : "false");

  occudeploy::OccPipelineOptions opt;
  opt.engines_dir = engines_dir;
  opt.voxel_pool_engine = voxel_pool_engine;
  if (!plugin_path.empty()) opt.plugin_library = plugin_path;
  if (!enable_backbone) opt.backbone_engine.clear();
  if (!enable_depthnet) opt.depthnet_engine.clear();
  if (!enable_voxel) opt.voxel_pool_engine.clear();
  if (!enable_preprocess) opt.preprocess_engine.clear();
  if (!enable_bev) opt.bev_engine.clear();
  occudeploy::OccPipeline pipe;
  if (!pipe.load(opt)) {
    std::fprintf(stderr,
                 "No engines loaded. Build engines first, e.g.\n"
                 "  python scripts/m4_align_and_build_engines.py\n"
                 "  python scripts/m5_hybrid_trt_eval.py\n");
    return 1;
  }
  std::printf("pipeline: %s\n", pipe.status_summary().c_str());

  cudaStream_t stream{};
  CUDA_CHECK(cudaStreamCreate(&stream));

  std::vector<SegmentResult> results;
  if (pipe.has_backbone()) {
    results.push_back(bench_segment(*pipe.backbone(), "img_backbone_neck",
                                    input_dir, seed, warmup, iters, stream));
    auto const& s = results.back();
    std::printf(
        "[%s] L0 p50/p95/p99 = %.3f / %.3f / %.3f ms | "
        "L1 p50/p95/p99 = %.3f / %.3f / %.3f ms\n",
        s.name.c_str(), s.l0.p50, s.l0.p95, s.l0.p99, s.l1.p50, s.l1.p95,
        s.l1.p99);
  }
  if (pipe.has_depthnet()) {
    results.push_back(bench_segment(*pipe.depthnet(), "depthnet_cnn",
                                    input_dir, seed, warmup, iters, stream));
    auto const& s = results.back();
    std::printf(
        "[%s] L0 p50/p95/p99 = %.3f / %.3f / %.3f ms | "
        "L1 p50/p95/p99 = %.3f / %.3f / %.3f ms\n",
        s.name.c_str(), s.l0.p50, s.l0.p95, s.l0.p99, s.l1.p50, s.l1.p95,
        s.l1.p99);
  }
  if (pipe.has_voxel_pool()) {
    // Prefer VoxelPool-specific input dir naming; fall back to --input-dir.
    results.push_back(bench_segment(*pipe.voxel_pool(), "voxel_pool", input_dir,
                                    seed, warmup, iters, stream));
    auto const& s = results.back();
    std::printf(
        "[%s] L0 p50/p95/p99 = %.3f / %.3f / %.3f ms | "
        "L1 p50/p95/p99 = %.3f / %.3f / %.3f ms\n",
        s.name.c_str(), s.l0.p50, s.l0.p95, s.l0.p99, s.l1.p50, s.l1.p95,
        s.l1.p99);
  }
  if (pipe.has_preprocess()) {
    results.push_back(bench_segment(*pipe.preprocess(), "pre_process",
                                    input_dir, seed, warmup, iters, stream));
    auto const& s = results.back();
    std::printf(
        "[%s] L0 p50/p95/p99 = %.3f / %.3f / %.3f ms | "
        "L1 p50/p95/p99 = %.3f / %.3f / %.3f ms\n",
        s.name.c_str(), s.l0.p50, s.l0.p95, s.l0.p99, s.l1.p50, s.l1.p95,
        s.l1.p99);
  }
  if (pipe.has_bev()) {
    results.push_back(bench_segment(*pipe.bev(), "bev_encoder_occ", input_dir,
                                    seed, warmup, iters, stream));
    auto const& s = results.back();
    std::printf(
        "[%s] L0 p50/p95/p99 = %.3f / %.3f / %.3f ms | "
        "L1 p50/p95/p99 = %.3f / %.3f / %.3f ms\n",
        s.name.c_str(), s.l0.p50, s.l0.p95, s.l0.p99, s.l1.p50, s.l1.p95,
        s.l1.p99);
  }

  CUDA_CHECK(cudaStreamDestroy(stream));

  std::string const note =
      "Per-segment latency. DepthNet CNN is TRT; pose/grid_sample cost-volume "
      "and ranks remain host. VoxelPool static (P,I); not full Occ E2E.";
  std::string json = to_json(results, platform, note);

  if (json_path.empty()) {
    auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
    fs::path out_dir = "evidence/M5";
    fs::create_directories(out_dir);
    json_path = (out_dir / ("runtime_bench_" + std::to_string(stamp) + ".json"))
                    .string();
  } else {
    fs::create_directories(fs::path(json_path).parent_path());
  }
  {
    std::ofstream f(json_path);
    f << json;
  }
  // Also write a stable latest pointer for scripts.
  {
    fs::path latest = fs::path(json_path).parent_path() / "runtime_bench_latest.json";
    std::ofstream f(latest);
    f << json;
  }
  std::printf("wrote %s\n", json_path.c_str());
  return 0;
}
