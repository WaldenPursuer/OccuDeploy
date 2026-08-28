#include "occudeploy/engine_runner.hpp"

#include <NvInferVersion.h>

#include <climits>
#include <cstdio>
#include <fstream>
#include <utility>

namespace occudeploy {
namespace {

#define CUDA_CHECK_RET(expr)                                                 \
  do {                                                                       \
    cudaError_t status_ = (expr);                                            \
    if (status_ != cudaSuccess) {                                            \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                   \
                   cudaGetErrorName(status_), __FILE__, __LINE__,            \
                   cudaGetErrorString(status_));                             \
      return false;                                                          \
    }                                                                        \
  } while (0)

}  // namespace

void TrtLogger::log(Severity severity, nvinfer1::AsciiChar const* msg) noexcept {
  if (severity <= Severity::kWARNING) {
    std::fprintf(stderr, "[TRT] %s\n", msg ? msg : "");
  }
}

TrtLogger& trt_logger() {
  static TrtLogger logger;
  return logger;
}

std::size_t dtype_bytes(nvinfer1::DataType dt) {
  using nvinfer1::DataType;
  switch (dt) {
    case DataType::kFLOAT:
      return 4;
    case DataType::kHALF:
      return 2;
    case DataType::kINT8:
      return 1;
    case DataType::kINT32:
      return 4;
    case DataType::kBOOL:
      return 1;
    case DataType::kUINT8:
      return 1;
    case DataType::kFP8:
      return 1;
    case DataType::kBF16:
      return 2;
    case DataType::kINT64:
      return 8;
    case DataType::kINT4:
      return 1;
#if NV_TENSORRT_MAJOR > 10 || (NV_TENSORRT_MAJOR == 10 && NV_TENSORRT_MINOR >= 8)
    case DataType::kFP4:
      return 1;
#endif
#if NV_TENSORRT_MAJOR >= 11
    case DataType::kE8M0:
      return 1;
#endif
    default:
      return 0;
  }
}

std::int64_t volume(nvinfer1::Dims const& dims) {
  if (dims.nbDims <= 0) return 0;
  std::int64_t v = 1;
  for (int i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] < 0) return 0;
    v *= dims.d[i];
  }
  return v;
}

EngineRunner::EngineRunner(std::string engine_path)
    : path_(std::move(engine_path)) {}

EngineRunner::~EngineRunner() { reset(); }

EngineRunner::EngineRunner(EngineRunner&& other) noexcept {
  *this = std::move(other);
}

EngineRunner& EngineRunner::operator=(EngineRunner&& other) noexcept {
  if (this == &other) return *this;
  reset();
  path_ = std::move(other.path_);
  runtime_ = other.runtime_;
  engine_ = other.engine_;
  context_ = other.context_;
  tensors_ = std::move(other.tensors_);
  device_ptrs_ = std::move(other.device_ptrs_);
  device_capacities_ = std::move(other.device_capacities_);
  profile_index_ = other.profile_index_;
  other.runtime_ = nullptr;
  other.engine_ = nullptr;
  other.context_ = nullptr;
  return *this;
}

void EngineRunner::reset() noexcept {
  free_device_buffers();
  // TRT 10+/11：delete 即可，不再调用 destroy()。
  delete context_;
  context_ = nullptr;
  delete engine_;
  engine_ = nullptr;
  delete runtime_;
  runtime_ = nullptr;
  tensors_.clear();
  profile_index_ = 0;
}

bool EngineRunner::refresh_tensor_meta() {
  tensors_.clear();
  if (!engine_ || !context_) return false;
  int32_t const n = engine_->getNbIOTensors();
  tensors_.reserve(static_cast<std::size_t>(n));
  for (int32_t i = 0; i < n; ++i) {
    char const* name = engine_->getIOTensorName(i);
    TensorInfo info;
    info.name = name ? name : "";
    info.mode = engine_->getTensorIOMode(name);
    info.dtype = engine_->getTensorDataType(name);
    info.shape = context_->getTensorShape(name);
    std::int64_t const vol = volume(info.shape);
    std::size_t const es = dtype_bytes(info.dtype);
    if (es == 0) {
      std::fprintf(stderr,
                   "EngineRunner: tensor '%s' has unsupported dtype\n",
                   info.name.c_str());
      return false;
    }
    info.bytes = vol > 0 ? static_cast<std::size_t>(vol) * es : 0;
    tensors_.push_back(std::move(info));
  }
  return true;
}

bool EngineRunner::load() {
  reset();
  if (path_.empty()) {
    std::fprintf(stderr, "EngineRunner: empty path\n");
    return false;
  }
  std::ifstream f(path_, std::ios::binary | std::ios::ate);
  if (!f) {
    std::fprintf(stderr, "EngineRunner: cannot open %s\n", path_.c_str());
    return false;
  }
  auto const sz = static_cast<std::size_t>(f.tellg());
  f.seekg(0);
  std::vector<char> blob(sz);
  f.read(blob.data(), static_cast<std::streamsize>(sz));
  if (!f) {
    std::fprintf(stderr, "EngineRunner: failed reading %s\n", path_.c_str());
    return false;
  }

  runtime_ = nvinfer1::createInferRuntime(trt_logger());
  if (!runtime_) {
    std::fprintf(stderr, "EngineRunner: createInferRuntime failed\n");
    return false;
  }
  engine_ = runtime_->deserializeCudaEngine(blob.data(), blob.size());
  if (!engine_) {
    std::fprintf(stderr, "EngineRunner: deserializeCudaEngine failed: %s\n",
                 path_.c_str());
    reset();
    return false;
  }
  context_ = engine_->createExecutionContext();
  if (!context_) {
    std::fprintf(stderr, "EngineRunner: createExecutionContext failed: %s\n",
                 path_.c_str());
    reset();
    return false;
  }
  if (!refresh_tensor_meta()) {
    reset();
    return false;
  }
  return true;
}

TensorInfo const* EngineRunner::find(std::string const& name) const {
  for (auto const& t : tensors_) {
    if (t.name == name) return &t;
  }
  return nullptr;
}

void EngineRunner::free_device_buffers() {
  for (auto& kv : device_ptrs_) {
    if (kv.second) {
      cudaFree(kv.second);
      kv.second = nullptr;
    }
  }
  device_ptrs_.clear();
  device_capacities_.clear();
}

bool EngineRunner::select_profile(int profile_index, cudaStream_t stream) {
  if (!loaded() || profile_index < 0 ||
      profile_index >= engine_->getNbOptimizationProfiles()) {
    std::fprintf(stderr, "EngineRunner: invalid optimization profile %d\n",
                 profile_index);
    return false;
  }
  if (!context_->setOptimizationProfileAsync(profile_index, stream)) {
    std::fprintf(stderr, "EngineRunner: set profile %d failed\n",
                 profile_index);
    return false;
  }
  profile_index_ = profile_index;
  return refresh_tensor_meta();
}

bool EngineRunner::set_input_shape(std::string const& name,
                                   nvinfer1::Dims const& shape) {
  if (!loaded() ||
      engine_->getTensorIOMode(name.c_str()) !=
          nvinfer1::TensorIOMode::kINPUT) {
    std::fprintf(stderr, "EngineRunner: '%s' is not an input\n", name.c_str());
    return false;
  }
  if (!context_->setInputShape(name.c_str(), shape)) {
    std::fprintf(stderr, "EngineRunner: setInputShape failed for %s\n",
                 name.c_str());
    return false;
  }
  return refresh_tensor_meta();
}

bool EngineRunner::set_input_shape(
    std::string const& name, std::vector<std::int64_t> const& shape) {
  if (shape.size() > nvinfer1::Dims::MAX_DIMS) return false;
  nvinfer1::Dims dims{};
  dims.nbDims = static_cast<int32_t>(shape.size());
  for (int i = 0; i < dims.nbDims; ++i) {
    if (shape[static_cast<std::size_t>(i)] <= 0 ||
        shape[static_cast<std::size_t>(i)] > INT32_MAX) {
      return false;
    }
    dims.d[i] =
        static_cast<int32_t>(shape[static_cast<std::size_t>(i)]);
  }
  return set_input_shape(name, dims);
}

bool EngineRunner::refresh_shapes() { return refresh_tensor_meta(); }

bool EngineRunner::allocate_device_buffers() {
  if (!loaded()) return false;
  for (auto const& t : tensors_) {
    std::size_t required = t.bytes;
    if (required == 0 &&
        t.mode == nvinfer1::TensorIOMode::kINPUT) {
      auto max_shape = engine_->getProfileShape(
          t.name.c_str(), profile_index_,
          nvinfer1::OptProfileSelector::kMAX);
      auto const vol = volume(max_shape);
      required = vol > 0
          ? static_cast<std::size_t>(vol) * dtype_bytes(t.dtype)
          : 0;
    }
    if (required == 0 &&
        t.mode == nvinfer1::TensorIOMode::kOUTPUT) {
      auto const max_bytes = context_->getMaxOutputSize(t.name.c_str());
      if (max_bytes > 0) required = static_cast<std::size_t>(max_bytes);
    }
    if (required == 0) {
      std::fprintf(stderr,
                   "EngineRunner: unresolved capacity for tensor '%s'\n",
                   t.name.c_str());
      return false;
    }
    auto cap = device_capacities_.find(t.name);
    if (cap != device_capacities_.end() && cap->second >= required &&
        device_ptrs_[t.name]) {
      continue;
    }
    auto ptr = device_ptrs_.find(t.name);
    if (ptr != device_ptrs_.end() && ptr->second) {
      CUDA_CHECK_RET(cudaFree(ptr->second));
    }
    void* new_ptr = nullptr;
    CUDA_CHECK_RET(cudaMalloc(&new_ptr, required));
    device_ptrs_[t.name] = new_ptr;
    device_capacities_[t.name] = required;
  }
  return bind_device_buffers();
}

void* EngineRunner::device_ptr(std::string const& name) const {
  auto it = device_ptrs_.find(name);
  return it == device_ptrs_.end() ? nullptr : it->second;
}

bool EngineRunner::bind_device_buffers() {
  if (!context_) return false;
  for (auto const& t : tensors_) {
    auto it = device_ptrs_.find(t.name);
    if (it == device_ptrs_.end() || !it->second) {
      std::fprintf(stderr, "EngineRunner: missing buffer for %s\n",
                   t.name.c_str());
      return false;
    }
    if (!context_->setTensorAddress(t.name.c_str(), it->second)) {
      std::fprintf(stderr, "EngineRunner: setTensorAddress failed for %s\n",
                   t.name.c_str());
      return false;
    }
  }
  return true;
}

bool EngineRunner::set_tensor_address(std::string const& name, void* ptr) {
  if (!context_) return false;
  return context_->setTensorAddress(name.c_str(), ptr);
}

bool EngineRunner::enqueue(cudaStream_t stream) {
  if (!context_) return false;
  if (!context_->allInputDimensionsSpecified()) {
    std::fprintf(stderr, "EngineRunner: dynamic input shapes not specified\n");
    return false;
  }
  return context_->enqueueV3(stream);
}

}  // namespace occudeploy
