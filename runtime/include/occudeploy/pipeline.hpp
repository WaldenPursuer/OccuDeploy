#pragma once

// M5 full C++/CUDA/TensorRT occupancy pipeline.

#include "occudeploy/engine_runner.hpp"
#include "occudeploy/geometry_ranks.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <string>

namespace occudeploy {

struct OccPipelineOptions {
  std::string engines_dir{"export/engines"};
  std::string plugin_library{
      "build/x86-release/plugins/voxel_pool_v3/"
      "libvoxel_pool_v3_plugin.so"};
  std::string backbone_engine{"seg_img_encoder_stereo_main_fp32.engine"};
  std::string stereo_ref_engine{"seg_stereo_ref_fp32.engine"};
  std::string depthnet_engine{"seg_depthnet_stereo_deploy_fp32.engine"};
  std::string bev_engine{"seg_bev_encoder_occ_fp32.engine"};
  std::string voxel_pool_engine{"voxel_pool_dynamic_fp32.engine"};
  std::string preprocess_engine{"seg_pre_process_fp32.engine"};
  bool allocate_buffers{true};
  bool require_voxel_pool{false};
  bool require_full_pipeline{false};
};

struct PreparedOccInput {
  // Frame order: key=0, adjacent=1, extra reference=2.
  std::array<float const*, 3> images{};
  std::array<float const*, 3> sensor_to_key_ego{};
  std::array<float const*, 3> intrinsics{};
  std::array<float const*, 3> post_rots{};
  std::array<float const*, 3> post_trans{};
  std::array<float const*, 3> mlp_input{};
  std::array<float const*, 2> current_to_adj_sensor{};
  float const* bda{nullptr};
  float const* frustum{nullptr};
  float const* cv_frustum{nullptr};
};

struct OccOutput {
  float* logits{nullptr};  // optional external device output
  std::size_t logits_elements{0};
};

class OccPipeline {
 public:
  OccPipeline();
  ~OccPipeline();
  OccPipeline(OccPipeline const&) = delete;
  OccPipeline& operator=(OccPipeline const&) = delete;

  // 加载存在的 engine；缺失段跳过（不算失败，除非 require_voxel_pool）。
  // 至少一个段成功则返回 true。
  bool load(OccPipelineOptions const& opt);

  bool has_backbone() const { return backbone_ && backbone_->loaded(); }
  bool has_stereo_ref() const {
    return stereo_ref_ && stereo_ref_->loaded();
  }
  bool has_bev() const { return bev_ && bev_->loaded(); }
  bool has_depthnet() const { return depthnet_ && depthnet_->loaded(); }
  bool has_preprocess() const {
    return preprocess_ && preprocess_->loaded();
  }
  bool has_voxel_pool() const {
    return voxel_pool_ && voxel_pool_->loaded();
  }

  EngineRunner* backbone() { return backbone_.get(); }
  EngineRunner* stereo_ref() { return stereo_ref_.get(); }
  EngineRunner* depthnet() { return depthnet_.get(); }
  EngineRunner* bev() { return bev_.get(); }
  EngineRunner* preprocess() { return preprocess_.get(); }
  EngineRunner* voxel_pool() { return voxel_pool_.get(); }
  EngineRunner const* backbone() const { return backbone_.get(); }
  EngineRunner const* stereo_ref() const { return stereo_ref_.get(); }
  EngineRunner const* depthnet() const { return depthnet_.get(); }
  EngineRunner const* bev() const { return bev_.get(); }
  EngineRunner const* preprocess() const { return preprocess_.get(); }
  EngineRunner const* voxel_pool() const { return voxel_pool_.get(); }

  std::string const& engines_dir() const { return engines_dir_; }
  std::string status_summary() const;
  bool full_pipeline_ready() const;

  // No allocation occurs in infer(). Input/output tensors are device-resident.
  // The output remains valid until the next infer() or pipeline destruction.
  bool infer(PreparedOccInput const& input, OccOutput* output,
             cudaStream_t stream = nullptr);
  float const* logits_device() const;
  std::size_t logits_elements() const;

 private:
  struct Impl;
  std::string engines_dir_;
  std::unique_ptr<Impl> impl_;
  std::unique_ptr<EngineRunner> backbone_;
  std::unique_ptr<EngineRunner> stereo_ref_;
  std::unique_ptr<EngineRunner> depthnet_;
  std::unique_ptr<EngineRunner> bev_;
  std::unique_ptr<EngineRunner> voxel_pool_;
  std::unique_ptr<EngineRunner> preprocess_;
};

}  // namespace occudeploy
