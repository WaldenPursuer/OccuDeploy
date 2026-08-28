#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <string>

namespace occudeploy {

struct PlatformInfo {
  std::string gpu;
  std::string model;
  std::string machine;
  int compute_major{0};
  int compute_minor{0};
  int cuda_driver{0};
  int cuda_runtime{0};
  std::size_t total_device_memory_bytes{0};
  bool is_jetson{false};
};

enum class AllocationPolicy {
  kDevice,
  kManaged,
};

PlatformInfo query_platform();
std::string platform_json(PlatformInfo const& info);

// M9 migration point. Production remains kDevice unless a board experiment
// explicitly selects managed memory and records that choice in evidence.
cudaError_t platform_allocate(void** pointer, std::size_t bytes,
                              AllocationPolicy policy);
cudaError_t platform_free(void* pointer);

}  // namespace occudeploy
