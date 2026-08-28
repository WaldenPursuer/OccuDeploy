// BEVPoolV2 CUDA kernel 正确性测试与 benchmark。
//
// 用法：
//   bevpool_test --golden <dir>            正确性（fp32/fp16 x atomic/segment）
//   bevpool_test --golden <dir> --bench \
//       [--warmup 200] [--iters 1000] [--json out.json]
//
// golden 目录由 python/occudeploy/gen_golden.py 生成。
// 退出码：0 通过；1 失败；77 golden 缺失（CTest 视为 SKIP）。

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "bevpool_kernels.h"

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

template <typename T>
std::vector<T> read_bin(const std::string& path, size_t expect_elems) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    std::fprintf(stderr, "missing file: %s\n", path.c_str());
    std::exit(77);
  }
  const size_t bytes = static_cast<size_t>(f.tellg());
  if (bytes != expect_elems * sizeof(T)) {
    std::fprintf(stderr, "size mismatch %s: got %zu want %zu\n", path.c_str(),
                 bytes, expect_elems * sizeof(T));
    std::exit(1);
  }
  std::vector<T> v(expect_elems);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), bytes);
  return v;
}

template <typename T>
T* to_device(const std::vector<T>& host) {
  T* dev = nullptr;
  CUDA_CHECK(cudaMalloc(&dev, host.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(dev, host.data(), host.size() * sizeof(T),
                        cudaMemcpyHostToDevice));
  return dev;
}

struct Meta {
  int B, N, D, fH, fW, C, Dz, Dy, Dx, P, I;
  long seed;
};

Meta read_meta(const std::string& dir) {
  std::ifstream f(dir + "/meta.txt");
  if (!f) {
    std::fprintf(stderr, "missing golden meta: %s/meta.txt\n", dir.c_str());
    std::exit(77);
  }
  Meta m{};
  f >> m.B >> m.N >> m.D >> m.fH >> m.fW >> m.C >> m.Dz >> m.Dy >> m.Dx >>
      m.P >> m.I >> m.seed;
  return m;
}

double percentile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  const double idx = q * (static_cast<double>(v.size()) - 1.0);
  const size_t lo = static_cast<size_t>(idx);
  const size_t hi = std::min(lo + 1, v.size() - 1);
  const double w = idx - static_cast<double>(lo);
  return v[lo] * (1.0 - w) + v[hi] * w;
}

struct CheckResult {
  double max_abs_err;
  bool pass;
};

CheckResult compare(const std::vector<float>& got,
                    const std::vector<float>& ref, double tol) {
  double max_err = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) -
                                          static_cast<double>(ref[i])));
  }
  return {max_err, max_err <= tol};
}

}  // namespace

int main(int argc, char** argv) {
  std::string golden_dir;
  std::string json_path;
  bool bench = false;
  int warmup = 200, iters = 1000;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--golden" && i + 1 < argc) golden_dir = argv[++i];
    else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
    else if (a == "--bench") bench = true;
    else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
    else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
  }
  if (golden_dir.empty()) {
    std::fprintf(stderr, "usage: bevpool_test --golden <dir> [--bench]\n");
    return 1;
  }

  const Meta m = read_meta(golden_dir);
  const size_t n_depth = static_cast<size_t>(m.B) * m.N * m.D * m.fH * m.fW;
  const size_t n_feat = static_cast<size_t>(m.B) * m.N * m.fH * m.fW * m.C;
  const size_t n_out =
      static_cast<size_t>(m.B) * m.Dz * m.Dy * m.Dx * m.C;

  const auto depth32 = read_bin<float>(golden_dir + "/depth_fp32.bin", n_depth);
  const auto feat32 = read_bin<float>(golden_dir + "/feat_fp32.bin", n_feat);
  const auto depth16 =
      read_bin<uint16_t>(golden_dir + "/depth_fp16.bin", n_depth);
  const auto feat16 = read_bin<uint16_t>(golden_dir + "/feat_fp16.bin", n_feat);
  const auto rd = read_bin<int32_t>(golden_dir + "/ranks_depth_i32.bin", m.P);
  const auto rf = read_bin<int32_t>(golden_dir + "/ranks_feat_i32.bin", m.P);
  const auto rb = read_bin<int32_t>(golden_dir + "/ranks_bev_i32.bin", m.P);
  const auto starts =
      read_bin<int32_t>(golden_dir + "/interval_starts_i32.bin", m.I);
  const auto lengths =
      read_bin<int32_t>(golden_dir + "/interval_lengths_i32.bin", m.I);
  const auto ref = read_bin<float>(golden_dir + "/out_ref_fp32.bin", n_out);

  float* d_depth32 = to_device(depth32);
  float* d_feat32 = to_device(feat32);
  __half* d_depth16 = reinterpret_cast<__half*>(to_device(depth16));
  __half* d_feat16 = reinterpret_cast<__half*>(to_device(feat16));
  int32_t* d_rd = to_device(rd);
  int32_t* d_rf = to_device(rf);
  int32_t* d_rb = to_device(rb);
  int32_t* d_starts = to_device(starts);
  int32_t* d_lengths = to_device(lengths);
  float* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, n_out * sizeof(float)));

  occudeploy::BevPoolDims dims{m.P, m.I, m.C, static_cast<int64_t>(n_out / m.C)};

  struct Variant {
    const char* name;
    occudeploy::BevPoolKernel kind;
    bool fp16;
    double tol;
  };
  // 容差依据：fp32 累加下，fp32 输入误差来自求和顺序（~1e-5 量级）；
  // fp16 输入的主项是输入量化误差（feat ~N(0,1) 时 ~1e-3 量级，段长放大）。
  const Variant variants[] = {
      {"atomic_fp32", occudeploy::BevPoolKernel::kAtomicBaseline, false, 1e-4},
      {"segment_fp32", occudeploy::BevPoolKernel::kSegmentReduce, false, 1e-4},
      {"atomic_fp16", occudeploy::BevPoolKernel::kAtomicBaseline, true, 5e-2},
      {"segment_fp16", occudeploy::BevPoolKernel::kSegmentReduce, true, 5e-2},
  };

  auto run_variant = [&](const Variant& v) -> cudaError_t {
    if (v.fp16) {
      return occudeploy::bevpool_forward<__half>(
          v.kind, dims, d_depth16, d_feat16, d_rd, d_rf, d_rb, d_starts,
          d_lengths, d_out, nullptr);
    }
    return occudeploy::bevpool_forward<float>(v.kind, dims, d_depth32,
                                              d_feat32, d_rd, d_rf, d_rb,
                                              d_starts, d_lengths, d_out,
                                              nullptr);
  };

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device=%s sm_%d%d  case P=%d I=%d C=%d out_voxels=%lld\n",
              prop.name, prop.major, prop.minor, m.P, m.I, m.C,
              static_cast<long long>(dims.out_voxels));

  bool all_pass = true;
  std::vector<float> host_out(n_out);
  std::string json = "{\n  \"device\": \"" + std::string(prop.name) +
                     "\",\n  \"case\": \"" + golden_dir + "\",\n";
  json += "  \"P\": " + std::to_string(m.P) +
          ", \"I\": " + std::to_string(m.I) +
          ", \"C\": " + std::to_string(m.C) + ",\n  \"variants\": {\n";

  for (size_t vi = 0; vi < 4; ++vi) {
    const Variant& v = variants[vi];
    CUDA_CHECK(cudaMemset(d_out, 0, n_out * sizeof(float)));
    CUDA_CHECK(run_variant(v));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host_out.data(), d_out, n_out * sizeof(float),
                          cudaMemcpyDeviceToHost));
    const CheckResult r = compare(host_out, ref, v.tol);
    all_pass = all_pass && r.pass;
    std::printf("[%-13s] max_abs_err=%.3e tol=%.0e %s\n", v.name,
                r.max_abs_err, v.tol, r.pass ? "PASS" : "FAIL");

    double p50 = -1, p95 = -1, p99 = -1, mean = -1;
    if (bench && r.pass) {
      for (int w = 0; w < warmup; ++w) {
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, n_out * sizeof(float)));
        CUDA_CHECK(run_variant(v));
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<double> ms(iters);
      cudaEvent_t beg, end;
      CUDA_CHECK(cudaEventCreate(&beg));
      CUDA_CHECK(cudaEventCreate(&end));
      double total = 0;
      for (int it = 0; it < iters; ++it) {
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, n_out * sizeof(float)));
        CUDA_CHECK(cudaEventRecord(beg));
        CUDA_CHECK(run_variant(v));
        CUDA_CHECK(cudaEventRecord(end));
        CUDA_CHECK(cudaEventSynchronize(end));
        float t = 0;
        CUDA_CHECK(cudaEventElapsedTime(&t, beg, end));
        ms[it] = t;
        total += t;
      }
      CUDA_CHECK(cudaEventDestroy(beg));
      CUDA_CHECK(cudaEventDestroy(end));
      mean = total / iters;
      p50 = percentile(ms, 0.50);
      p95 = percentile(ms, 0.95);
      p99 = percentile(ms, 0.99);
      std::printf("  bench iters=%d mean=%.4f ms p50=%.4f p95=%.4f p99=%.4f\n",
                  iters, mean, p50, p95, p99);
    }
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "    \"%s\": {\"max_abs_err\": %.6e, \"pass\": %s, "
                  "\"mean_ms\": %.6f, \"p50_ms\": %.6f, \"p95_ms\": %.6f, "
                  "\"p99_ms\": %.6f}%s\n",
                  v.name, r.max_abs_err, r.pass ? "true" : "false", mean, p50,
                  p95, p99, vi + 1 < 4 ? "," : "");
    json += buf;
  }
  json += "  },\n  \"warmup\": " + std::to_string(warmup) +
          ", \"iters\": " + std::to_string(iters) + "\n}\n";

  if (!json_path.empty()) {
    std::ofstream jf(json_path);
    jf << json;
    std::printf("json written: %s\n", json_path.c_str());
  }

  CUDA_CHECK(cudaFree(d_depth32));
  CUDA_CHECK(cudaFree(d_feat32));
  CUDA_CHECK(cudaFree(d_depth16));
  CUDA_CHECK(cudaFree(d_feat16));
  CUDA_CHECK(cudaFree(d_rd));
  CUDA_CHECK(cudaFree(d_rf));
  CUDA_CHECK(cudaFree(d_rb));
  CUDA_CHECK(cudaFree(d_starts));
  CUDA_CHECK(cudaFree(d_lengths));
  CUDA_CHECK(cudaFree(d_out));
  return all_pass ? 0 : 1;
}
