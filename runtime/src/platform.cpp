#include "occudeploy/platform.hpp"

#include <sys/utsname.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>

namespace occudeploy {
namespace {

std::string read_text(char const* path) {
  std::ifstream stream(path);
  if (!stream) return {};
  std::ostringstream buffer;
  buffer << stream.rdbuf();
  std::string value = buffer.str();
  value.erase(std::remove(value.begin(), value.end(), '\0'), value.end());
  while (!value.empty() &&
         (value.back() == '\n' || value.back() == '\r' || value.back() == ' '))
    value.pop_back();
  return value;
}

std::string escape_json(std::string const& value) {
  std::string escaped;
  escaped.reserve(value.size());
  for (char c : value) {
    if (c == '"' || c == '\\') escaped.push_back('\\');
    if (c == '\n') {
      escaped += "\\n";
    } else {
      escaped.push_back(c);
    }
  }
  return escaped;
}

}  // namespace

PlatformInfo query_platform() {
  PlatformInfo info;
  cudaDeviceProp device{};
  if (cudaGetDeviceProperties(&device, 0) == cudaSuccess) {
    info.gpu = device.name;
    info.compute_major = device.major;
    info.compute_minor = device.minor;
    info.total_device_memory_bytes = device.totalGlobalMem;
  }
  cudaDriverGetVersion(&info.cuda_driver);
  cudaRuntimeGetVersion(&info.cuda_runtime);

  info.model = read_text("/proc/device-tree/model");
  std::string const tegra_release = read_text("/etc/nv_tegra_release");
  std::string lower_model = info.model;
  std::transform(lower_model.begin(), lower_model.end(), lower_model.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  info.is_jetson = !tegra_release.empty() ||
                   lower_model.find("jetson") != std::string::npos;

  utsname system{};
  if (uname(&system) == 0) info.machine = system.machine;
  if (info.model.empty()) info.model = info.is_jetson ? "Jetson" : "unknown";
  if (info.machine.empty()) info.machine = "unknown";
  return info;
}

std::string platform_json(PlatformInfo const& info) {
  std::ostringstream json;
  json << "{\"gpu\":\"" << escape_json(info.gpu) << "\""
       << ",\"model\":\"" << escape_json(info.model) << "\""
       << ",\"machine\":\"" << escape_json(info.machine) << "\""
       << ",\"is_jetson\":" << (info.is_jetson ? "true" : "false")
       << ",\"compute_capability\":\"" << info.compute_major << "."
       << info.compute_minor << "\""
       << ",\"cuda_driver\":" << info.cuda_driver
       << ",\"cuda_runtime\":" << info.cuda_runtime
       << ",\"total_device_memory_bytes\":" << info.total_device_memory_bytes
       << "}";
  return json.str();
}

cudaError_t platform_allocate(void** pointer, std::size_t bytes,
                              AllocationPolicy policy) {
  if (!pointer) return cudaErrorInvalidValue;
  if (policy == AllocationPolicy::kManaged)
    return cudaMallocManaged(pointer, bytes, cudaMemAttachGlobal);
  return cudaMalloc(pointer, bytes);
}

cudaError_t platform_free(void* pointer) { return cudaFree(pointer); }

}  // namespace occudeploy
