// TensorRT IPluginV3 版 BEVPoolV2（VoxelPool）插件。
//
// 输入（7 个，顺序固定）：
//   0 depth            (B, N, D, fH, fW)   fp32/fp16
//   1 feat             (B, N, fH, fW, C)   fp32/fp16（与 depth 同 dtype）
//   2 ranks_depth      (P,)                int32
//   3 ranks_feat       (P,)                int32
//   4 ranks_bev        (P,)                int32（升序）
//   5 interval_starts  (I,)                int32
//   6 interval_lengths (I,)                int32
// 输出（1 个）：
//   0 bev_feat         (B, Dz, Dy, Dx, C)  fp32（fp32 累加结果直接输出）
//
// 属性：dz/dy/dx（输出网格）、kernel（0=atomic baseline，1=segment reduce）。
// 运行期 P/I 一律从 PluginTensorDesc 实际维度读取，不使用 build 期 profile 值。

#include <NvInfer.h>
#include <NvInferRuntimePlugin.h>
#include <cuda_fp16.h>

#include <cstring>
#include <string>
#include <vector>

#include "bevpool_kernels.h"

using namespace nvinfer1;

namespace occudeploy {
namespace {

constexpr char const* kPluginName = "VoxelPool";
constexpr char const* kPluginVersion = "1";
constexpr char const* kPluginNamespace = "occudeploy";

constexpr int32_t kNbInputs = 7;
constexpr int32_t kIdxDepth = 0, kIdxFeat = 1, kIdxRanksDepth = 2,
                  kIdxRanksFeat = 3, kIdxRanksBev = 4, kIdxIntervalStarts = 5,
                  kIdxIntervalLengths = 6, kIdxOutput = kNbInputs;

struct VoxelPoolParams {
  int32_t dz{1};
  int32_t dy{0};
  int32_t dx{0};
  int32_t kernel{1};  // 默认 segment；实际选型以 benchmark 证据为准
};

class VoxelPoolPlugin : public IPluginV3,
                        public IPluginV3OneCore,
                        public IPluginV3OneBuild,
                        public IPluginV3OneRuntime {
 public:
  explicit VoxelPoolPlugin(VoxelPoolParams params) : params_(params) {
    initFieldsToSerialize();
  }

  // ---- IPluginV3 ----
  IPluginCapability* getCapabilityInterface(
      PluginCapabilityType type) noexcept override {
    if (type == PluginCapabilityType::kBUILD)
      return static_cast<IPluginV3OneBuild*>(this);
    if (type == PluginCapabilityType::kRUNTIME)
      return static_cast<IPluginV3OneRuntime*>(this);
    return static_cast<IPluginV3OneCore*>(this);
  }

  IPluginV3* clone() noexcept override {
    return new (std::nothrow) VoxelPoolPlugin(params_);
  }

  // ---- IPluginV3OneCore ----
  AsciiChar const* getPluginName() const noexcept override {
    return kPluginName;
  }
  AsciiChar const* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  AsciiChar const* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

  // ---- IPluginV3OneBuild ----
  int32_t getNbOutputs() const noexcept override { return 1; }

  int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t,
                          DynamicPluginTensorDesc const*,
                          int32_t) noexcept override {
    // profile 维度不缓存：运行期一律从描述符读取（见 enqueue）。
    return 0;
  }

  bool supportsFormatCombination(int32_t pos,
                                 DynamicPluginTensorDesc const* inOut,
                                 int32_t nbInputs,
                                 int32_t nbOutputs) noexcept override {
    if (nbInputs != kNbInputs || nbOutputs != 1) return false;
    const auto& desc = inOut[pos].desc;
    if (desc.format != TensorFormat::kLINEAR) return false;
    switch (pos) {
      case kIdxDepth:
        return desc.type == DataType::kFLOAT || desc.type == DataType::kHALF;
      case kIdxFeat:
        return desc.type == inOut[kIdxDepth].desc.type;  // 与 depth 同精度
      case kIdxRanksDepth:
      case kIdxRanksFeat:
      case kIdxRanksBev:
      case kIdxIntervalStarts:
      case kIdxIntervalLengths:
        return desc.type == DataType::kINT32;  // 坐标/索引不随特征精度改变
      case kIdxOutput:
        return desc.type == DataType::kFLOAT;  // fp32 累加直接输出
      default:
        return false;
    }
  }

  int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs,
                             DataType const*, int32_t) const noexcept override {
    if (nbOutputs != 1) return -1;
    outputTypes[0] = DataType::kFLOAT;
    return 0;
  }

  int32_t getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
                          DimsExprs const*, int32_t, DimsExprs* outputs,
                          int32_t nbOutputs,
                          IExprBuilder& exprBuilder) noexcept override {
    if (nbInputs != kNbInputs || nbOutputs != 1) return -1;
    if (inputs[kIdxDepth].nbDims != 5 || inputs[kIdxFeat].nbDims != 5)
      return -1;
    outputs[0].nbDims = 5;
    outputs[0].d[0] = inputs[kIdxDepth].d[0];               // B
    outputs[0].d[1] = exprBuilder.constant(params_.dz);      // Dz
    outputs[0].d[2] = exprBuilder.constant(params_.dy);      // Dy
    outputs[0].d[3] = exprBuilder.constant(params_.dx);      // Dx
    outputs[0].d[4] = inputs[kIdxFeat].d[4];                 // C
    return 0;
  }

  size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t,
                          DynamicPluginTensorDesc const*,
                          int32_t) const noexcept override {
    return 0;
  }

  // ---- IPluginV3OneRuntime ----
  int32_t setTactic(int32_t) noexcept override { return 0; }

  int32_t onShapeChange(PluginTensorDesc const*, int32_t,
                        PluginTensorDesc const*, int32_t) noexcept override {
    return 0;
  }

  int32_t enqueue(PluginTensorDesc const* inputDesc,
                  PluginTensorDesc const* outputDesc, void const* const* inputs,
                  void* const* outputs, void*,
                  cudaStream_t stream) noexcept override {
    // 运行期真实维度只信描述符
    const Dims& dOut = outputDesc[0].dims;
    int64_t outElems = 1;
    for (int32_t i = 0; i < dOut.nbDims; ++i) outElems *= dOut.d[i];
    const int32_t channels = static_cast<int32_t>(dOut.d[dOut.nbDims - 1]);

    BevPoolDims dims{};
    dims.num_points = static_cast<int32_t>(inputDesc[kIdxRanksBev].dims.d[0]);
    dims.num_intervals =
        static_cast<int32_t>(inputDesc[kIdxIntervalStarts].dims.d[0]);
    dims.channels = channels;
    dims.out_voxels = outElems / channels;

    float* out = static_cast<float*>(outputs[0]);
    // 两种 kernel 都要求输出起始为零（atomic 全程累加；segment 只写非空段）
    cudaError_t err =
        cudaMemsetAsync(out, 0, static_cast<size_t>(outElems) * sizeof(float),
                        stream);
    if (err != cudaSuccess) return -1;
    if (dims.num_points == 0 || dims.num_intervals == 0) return 0;  // 空输入合法

    const auto kind = params_.kernel == 0 ? BevPoolKernel::kAtomicBaseline
                                          : BevPoolKernel::kSegmentReduce;
    const auto* rd = static_cast<const int32_t*>(inputs[kIdxRanksDepth]);
    const auto* rf = static_cast<const int32_t*>(inputs[kIdxRanksFeat]);
    const auto* rb = static_cast<const int32_t*>(inputs[kIdxRanksBev]);
    const auto* is = static_cast<const int32_t*>(inputs[kIdxIntervalStarts]);
    const auto* il = static_cast<const int32_t*>(inputs[kIdxIntervalLengths]);

    if (inputDesc[kIdxDepth].type == DataType::kHALF) {
      err = bevpool_forward<__half>(
          kind, dims, static_cast<const __half*>(inputs[kIdxDepth]),
          static_cast<const __half*>(inputs[kIdxFeat]), rd, rf, rb, is, il, out,
          stream);
    } else {
      err = bevpool_forward<float>(
          kind, dims, static_cast<const float*>(inputs[kIdxDepth]),
          static_cast<const float*>(inputs[kIdxFeat]), rd, rf, rb, is, il, out,
          stream);
    }
    return err == cudaSuccess ? 0 : -1;
  }

  IPluginV3* attachToContext(IPluginResourceContext*) noexcept override {
    return clone();
  }

  PluginFieldCollection const* getFieldsToSerialize() noexcept override {
    return &fc_;
  }

 private:
  void initFieldsToSerialize() {
    fields_.clear();
    fields_.emplace_back("dz", &params_.dz, PluginFieldType::kINT32, 1);
    fields_.emplace_back("dy", &params_.dy, PluginFieldType::kINT32, 1);
    fields_.emplace_back("dx", &params_.dx, PluginFieldType::kINT32, 1);
    fields_.emplace_back("kernel", &params_.kernel, PluginFieldType::kINT32, 1);
    fc_.nbFields = static_cast<int32_t>(fields_.size());
    fc_.fields = fields_.data();
  }

  VoxelPoolParams params_;
  std::vector<PluginField> fields_;
  PluginFieldCollection fc_{};
};

class VoxelPoolPluginCreator : public IPluginCreatorV3One {
 public:
  VoxelPoolPluginCreator() {
    fields_.emplace_back("dz", nullptr, PluginFieldType::kINT32, 1);
    fields_.emplace_back("dy", nullptr, PluginFieldType::kINT32, 1);
    fields_.emplace_back("dx", nullptr, PluginFieldType::kINT32, 1);
    fields_.emplace_back("kernel", nullptr, PluginFieldType::kINT32, 1);
    fc_.nbFields = static_cast<int32_t>(fields_.size());
    fc_.fields = fields_.data();
  }

  AsciiChar const* getPluginName() const noexcept override {
    return kPluginName;
  }
  AsciiChar const* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  AsciiChar const* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }
  PluginFieldCollection const* getFieldNames() noexcept override {
    return &fc_;
  }

  IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc,
                          TensorRTPhase) noexcept override {
    if (fc == nullptr) return nullptr;
    VoxelPoolParams params;
    for (int32_t i = 0; i < fc->nbFields; ++i) {
      const PluginField& f = fc->fields[i];
      if (f.data == nullptr || f.type != PluginFieldType::kINT32) continue;
      const int32_t v = *static_cast<const int32_t*>(f.data);
      if (std::strcmp(f.name, "dz") == 0) params.dz = v;
      else if (std::strcmp(f.name, "dy") == 0) params.dy = v;
      else if (std::strcmp(f.name, "dx") == 0) params.dx = v;
      else if (std::strcmp(f.name, "kernel") == 0) params.kernel = v;
    }
    if (params.dy <= 0 || params.dx <= 0 || params.dz <= 0) return nullptr;
    return new (std::nothrow) VoxelPoolPlugin(params);
  }

 private:
  std::vector<PluginField> fields_;
  PluginFieldCollection fc_{};
};

// 不用 REGISTER_TENSORRT_PLUGIN：该宏以空 namespace 注册，
// 与 creator 自身声明的 "occudeploy" namespace 不一致，会导致查找失败。
VoxelPoolPluginCreator gVoxelPoolCreator;
struct VoxelPoolRegistrar {
  VoxelPoolRegistrar() {
    getPluginRegistry()->registerCreator(gVoxelPoolCreator, kPluginNamespace);
  }
};
VoxelPoolRegistrar gVoxelPoolRegistrar;

}  // namespace
}  // namespace occudeploy
