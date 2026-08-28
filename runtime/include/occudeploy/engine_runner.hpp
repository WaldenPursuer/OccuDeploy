#pragma once

// TensorRT 11 RAII wrapper：ICudaEngine + IExecutionContext。
// 使用 tensor address API（setTensorAddress / enqueueV3）；TRT 11 无需 EXPLICIT_BATCH。

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace occudeploy {

class TrtLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, nvinfer1::AsciiChar const* msg) noexcept override;
};

// Process-lifetime logger (TRT Runtime holds a non-owning reference).
TrtLogger& trt_logger();

// element size for TensorRT DataType (bytes per element; packed types return 1).
std::size_t dtype_bytes(nvinfer1::DataType dt);

// product of dims; returns 0 if any dim is negative (dynamic / unset).
std::int64_t volume(nvinfer1::Dims const& dims);

struct TensorInfo {
  std::string name;
  nvinfer1::TensorIOMode mode{nvinfer1::TensorIOMode::kNONE};
  nvinfer1::DataType dtype{nvinfer1::DataType::kFLOAT};
  nvinfer1::Dims shape{};
  std::size_t bytes{0};
};

// Move-only RAII owner of Runtime/Engine/Context and optional device IO buffers.
class EngineRunner {
 public:
  EngineRunner() = default;
  explicit EngineRunner(std::string engine_path);
  ~EngineRunner();

  EngineRunner(EngineRunner const&) = delete;
  EngineRunner& operator=(EngineRunner const&) = delete;
  EngineRunner(EngineRunner&&) noexcept;
  EngineRunner& operator=(EngineRunner&&) noexcept;

  // Deserialize engine from path_; creates execution context. Returns false on failure.
  bool load();

  bool loaded() const { return engine_ != nullptr && context_ != nullptr; }
  std::string const& path() const { return path_; }

  std::vector<TensorInfo> const& tensors() const { return tensors_; }
  TensorInfo const* find(std::string const& name) const;

  // Select an optimization profile and set a runtime input shape.
  bool select_profile(int profile_index, cudaStream_t stream = nullptr);
  bool set_input_shape(std::string const& name, nvinfer1::Dims const& shape);
  bool set_input_shape(std::string const& name,
                       std::vector<std::int64_t> const& shape);
  // Refresh context-resolved tensor metadata after input shape changes.
  bool refresh_shapes();

  // Allocate/grow capacity buffers for every IO tensor. Dynamic inputs use
  // the active profile maximum until a concrete shape has been selected.
  bool allocate_device_buffers();
  void free_device_buffers();

  void* device_ptr(std::string const& name) const;
  // Bind all allocated device buffers via setTensorAddress.
  bool bind_device_buffers();

  bool set_tensor_address(std::string const& name, void* ptr);
  // enqueueV3 on the given CUDA stream (nullptr = default stream).
  bool enqueue(cudaStream_t stream);

  nvinfer1::ICudaEngine* engine() const { return engine_; }
  nvinfer1::IExecutionContext* context() const { return context_; }
  int profile_index() const { return profile_index_; }

 private:
  void reset() noexcept;
  bool refresh_tensor_meta();

  std::string path_;
  nvinfer1::IRuntime* runtime_{nullptr};
  nvinfer1::ICudaEngine* engine_{nullptr};
  nvinfer1::IExecutionContext* context_{nullptr};
  std::vector<TensorInfo> tensors_;
  std::unordered_map<std::string, void*> device_ptrs_;
  std::unordered_map<std::string, std::size_t> device_capacities_;
  int profile_index_{0};
};

}  // namespace occudeploy
