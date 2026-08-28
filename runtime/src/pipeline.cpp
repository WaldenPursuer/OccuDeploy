#include "occudeploy/pipeline.hpp"

#include "occudeploy/cost_volume.hpp"
#include "occudeploy/tensor_ops.hpp"

#include <dlfcn.h>
#include <nvtx3/nvToolsExt.h>

#include <array>
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <vector>

namespace occudeploy {
namespace fs = std::filesystem;

namespace {

constexpr std::size_t kImgFeatElements = 6ULL * 256 * 24 * 44;
constexpr std::size_t kStereoElements = 6ULL * 256 * 96 * 176;
constexpr std::size_t kCostElements = 6ULL * 88 * 96 * 176;
constexpr std::size_t kDepthElements = 6ULL * 88 * 24 * 44;
constexpr std::size_t kFeatureElements = 6ULL * 24 * 44 * 32;
constexpr std::size_t kPoolElements = 16ULL * 200 * 200 * 32;
constexpr std::size_t kBevPackElements = 64ULL * 16 * 200 * 200;
constexpr std::size_t kLogitsElements = 200ULL * 200 * 16 * 18;

bool alloc_float(float** ptr, std::size_t elements) {
  return cudaMalloc(reinterpret_cast<void**>(ptr),
                    elements * sizeof(float)) == cudaSuccess;
}

struct NvtxRange {
  explicit NvtxRange(char const* name) { nvtxRangePushA(name); }
  ~NvtxRange() { nvtxRangePop(); }
};

}  // namespace

struct OccPipeline::Impl {
  void* plugin_handle{nullptr};
  cudaStream_t stream{nullptr};
  GeometryRanks ranks;
  float* img_feat{nullptr};
  std::array<float*, 2> stereo{};
  float* cost{nullptr};
  void* cost_workspace{nullptr};
  float* depth{nullptr};
  float* feature{nullptr};
  float* pool_bzyxc{nullptr};
  float* pool_bczyx{nullptr};
  float* bev_pack{nullptr};
  float* logits{nullptr};

  ~Impl() { reset(); }

  void reset() {
    if (stream) cudaStreamSynchronize(stream);
    cudaFree(img_feat);
    cudaFree(stereo[0]);
    cudaFree(stereo[1]);
    cudaFree(cost);
    cudaFree(cost_workspace);
    cudaFree(depth);
    cudaFree(feature);
    cudaFree(pool_bzyxc);
    cudaFree(pool_bczyx);
    cudaFree(bev_pack);
    cudaFree(logits);
    if (stream) cudaStreamDestroy(stream);
    stream = nullptr;
    img_feat = nullptr;
    stereo = {};
    cost = nullptr;
    cost_workspace = nullptr;
    depth = nullptr;
    feature = nullptr;
    pool_bzyxc = nullptr;
    pool_bczyx = nullptr;
    bev_pack = nullptr;
    logits = nullptr;
    if (plugin_handle) dlclose(plugin_handle);
    plugin_handle = nullptr;
  }

  bool allocate() {
    CostVolumeShape shape;
    return cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
               cudaSuccess &&
           ranks.initialize(557568) &&
           alloc_float(&img_feat, kImgFeatElements) &&
           alloc_float(&stereo[0], kStereoElements) &&
           alloc_float(&stereo[1], kStereoElements) &&
           alloc_float(&cost, kCostElements) &&
           cudaMalloc(&cost_workspace,
                      cost_volume_workspace_bytes(shape)) == cudaSuccess &&
           alloc_float(&depth, kDepthElements) &&
           alloc_float(&feature, kFeatureElements) &&
           alloc_float(&pool_bzyxc, kPoolElements) &&
           alloc_float(&pool_bczyx, kPoolElements) &&
           alloc_float(&bev_pack, kBevPackElements) &&
           alloc_float(&logits, kLogitsElements);
  }
};

OccPipeline::OccPipeline() : impl_(std::make_unique<Impl>()) {}
OccPipeline::~OccPipeline() = default;

bool OccPipeline::load(OccPipelineOptions const& opt) {
  backbone_.reset();
  stereo_ref_.reset();
  depthnet_.reset();
  bev_.reset();
  voxel_pool_.reset();
  preprocess_.reset();
  impl_->reset();
  engines_dir_ = opt.engines_dir;

  if (!opt.plugin_library.empty()) {
    impl_->plugin_handle =
        dlopen(opt.plugin_library.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!impl_->plugin_handle) {
      std::fprintf(stderr, "[OccPipeline] plugin load failed: %s (%s)\n",
                   opt.plugin_library.c_str(), dlerror());
      if (opt.require_voxel_pool || opt.require_full_pipeline) return false;
    }
  }

  auto try_load = [&](std::string const& filename,
                      std::unique_ptr<EngineRunner>& slot,
                      char const* label) -> bool {
    if (filename.empty()) return false;
    fs::path p = fs::path(opt.engines_dir) / filename;
    if (!fs::exists(p)) {
      std::fprintf(stderr, "[OccPipeline] skip %s (missing %s)\n", label,
                   p.string().c_str());
      return false;
    }
    auto runner = std::make_unique<EngineRunner>(p.string());
    if (!runner->load()) {
      std::fprintf(stderr, "[OccPipeline] failed to load %s: %s\n", label,
                   p.string().c_str());
      return false;
    }
    if (opt.allocate_buffers && !runner->allocate_device_buffers()) {
      std::fprintf(stderr, "[OccPipeline] buffer alloc failed for %s\n",
                   label);
      return false;
    }
    std::fprintf(stderr, "[OccPipeline] loaded %s (%s)\n", label,
                 p.string().c_str());
    slot = std::move(runner);
    return true;
  };

  bool ok_bb = try_load(opt.backbone_engine, backbone_, "backbone");
  bool ok_ref =
      try_load(opt.stereo_ref_engine, stereo_ref_, "stereo_ref");
  bool ok_dn = try_load(opt.depthnet_engine, depthnet_, "depthnet_cnn");
  bool ok_vp = try_load(opt.voxel_pool_engine, voxel_pool_, "voxel_pool");
  bool ok_pp = try_load(opt.preprocess_engine, preprocess_, "pre_process");
  bool ok_bev = try_load(opt.bev_engine, bev_, "bev_encoder_occ");

  if (opt.require_voxel_pool && !ok_vp) {
    std::fprintf(stderr,
                 "[OccPipeline] require_voxel_pool but engine missing/failed "
                 "under %s\n",
                 opt.engines_dir.c_str());
    return false;
  }

  if (!ok_bb && !ok_ref && !ok_dn && !ok_vp && !ok_pp && !ok_bev) {
    std::fprintf(stderr,
                 "[OccPipeline] no engines loaded under %s\n",
                 opt.engines_dir.c_str());
    return false;
  }
  if (ok_bb && ok_ref && ok_dn && ok_vp && ok_pp && ok_bev &&
      !impl_->allocate()) {
    std::fprintf(stderr, "[OccPipeline] full pipeline allocation failed\n");
    return false;
  }
  if (opt.require_full_pipeline && !full_pipeline_ready()) {
    std::fprintf(stderr, "[OccPipeline] full pipeline required but incomplete\n");
    return false;
  }
  return true;
}

bool OccPipeline::full_pipeline_ready() const {
  return has_backbone() && has_stereo_ref() && has_depthnet() &&
         has_voxel_pool() && has_preprocess() && has_bev() && impl_->logits;
}

bool OccPipeline::infer(PreparedOccInput const& input, OccOutput* output,
                        cudaStream_t stream) {
  if (!full_pipeline_ready() || !output || !input.bda || !input.frustum ||
      !input.cv_frustum)
    return false;
  for (int fid = 0; fid < 3; ++fid) {
    if (!input.images[fid] || !input.sensor_to_key_ego[fid] ||
        !input.intrinsics[fid] || !input.post_rots[fid] ||
        !input.post_trans[fid] || !input.mlp_input[fid])
      return false;
    if (fid < 2 && !input.current_to_adj_sensor[fid]) return false;
  }
  if (!stream) stream = impl_->stream;

  // extra_ref -> adjacent -> key, matching BEVStereo4D exactly.
  {
    NvtxRange range("m5/stereo_ref_trt");
    if (!stereo_ref_->set_tensor_address(
            "images", const_cast<float*>(input.images[2])) ||
        !stereo_ref_->set_tensor_address("stereo_feat", impl_->stereo[0]) ||
        !stereo_ref_->enqueue(stream))
      return false;
  }

  int previous = 0;
  for (int fid = 1; fid >= 0; --fid) {
    int const current = 1 - previous;
    {
      NvtxRange range("m5/main_encoder_trt");
      if (!backbone_->set_tensor_address(
              "images", const_cast<float*>(input.images[fid])) ||
          !backbone_->set_tensor_address("img_feat", impl_->img_feat) ||
          !backbone_->set_tensor_address("stereo_feat",
                                         impl_->stereo[current]) ||
          !backbone_->enqueue(stream))
        return false;
    }

    {
      NvtxRange range("m5/cost_volume_cuda");
      CostVolumeShape cv_shape;
      auto const cost_status = launch_cost_volume(
          impl_->stereo[previous], impl_->stereo[current], input.cv_frustum,
          input.current_to_adj_sensor[fid], input.intrinsics[fid],
          input.post_rots[fid], input.post_trans[fid], cv_shape,
          impl_->cost_workspace, impl_->cost, stream);
      if (cost_status != cudaSuccess) return false;
    }

    {
      NvtxRange range("m5/depthnet_trt");
      if (!depthnet_->set_tensor_address("img_feat", impl_->img_feat) ||
          !depthnet_->set_tensor_address(
              "mlp_input", const_cast<float*>(input.mlp_input[fid])) ||
          !depthnet_->set_tensor_address("cost_volume", impl_->cost) ||
          !depthnet_->set_tensor_address("depth", impl_->depth) ||
          !depthnet_->set_tensor_address("feat_bnhwc", impl_->feature) ||
          !depthnet_->enqueue(stream))
        return false;
    }

    GeometryInput geometry_input{
        input.frustum, input.sensor_to_key_ego[fid],
        input.intrinsics[fid], input.post_rots[fid],
        input.post_trans[fid], input.bda};
    GeometryShape geometry_shape;
    {
      NvtxRange range("m5/geometry_ranks_cuda");
      if (!impl_->ranks.generate(geometry_input, geometry_shape, stream))
        return false;
    }
    int points = 0, intervals = 0;
    if (!impl_->ranks.read_counts_async(&points, &intervals, stream) ||
        cudaStreamSynchronize(stream) != cudaSuccess ||
        points <= 0 || intervals <= 0)
      return false;
    auto ranks = impl_->ranks.view(points, intervals);
    for (char const* name :
         {"ranks_depth", "ranks_feat", "ranks_bev"}) {
      if (!voxel_pool_->set_input_shape(
              name, std::vector<std::int64_t>{points}))
        return false;
    }
    for (char const* name : {"interval_starts", "interval_lengths"}) {
      if (!voxel_pool_->set_input_shape(
              name, std::vector<std::int64_t>{intervals}))
        return false;
    }
    {
      NvtxRange range("m5/voxel_pool_dynamic_trt");
      if (!voxel_pool_->set_tensor_address("depth", impl_->depth) ||
        !voxel_pool_->set_tensor_address("feat", impl_->feature) ||
        !voxel_pool_->set_tensor_address(
            "ranks_depth", const_cast<int*>(ranks.ranks_depth)) ||
        !voxel_pool_->set_tensor_address(
            "ranks_feat", const_cast<int*>(ranks.ranks_feat)) ||
        !voxel_pool_->set_tensor_address(
            "ranks_bev", const_cast<int*>(ranks.ranks_bev)) ||
        !voxel_pool_->set_tensor_address(
            "interval_starts", const_cast<int*>(ranks.interval_starts)) ||
        !voxel_pool_->set_tensor_address(
            "interval_lengths", const_cast<int*>(ranks.interval_lengths)) ||
        !voxel_pool_->set_tensor_address("bev_feat", impl_->pool_bzyxc) ||
          !voxel_pool_->enqueue(stream))
        return false;
    }
    if (launch_bzyxc_to_bczyx(impl_->pool_bzyxc, impl_->pool_bczyx, 1, 16,
                              200, 200, 32, stream) != cudaSuccess)
      return false;
    std::size_t const pack_offset =
        static_cast<std::size_t>(1 - fid) * 32 * 16 * 200 * 200;
    {
      NvtxRange range("m5/preprocess_trt");
      if (!preprocess_->set_tensor_address("bev_pool", impl_->pool_bczyx) ||
          !preprocess_->set_tensor_address(
              "bev_preprocessed", impl_->bev_pack + pack_offset) ||
          !preprocess_->enqueue(stream))
        return false;
    }
    previous = current;
  }

  float* logits = output->logits ? output->logits : impl_->logits;
  if (output->logits && output->logits_elements < kLogitsElements)
    return false;
  {
    NvtxRange range("m5/bev_occ_trt");
    if (!bev_->set_tensor_address("bev_feat", impl_->bev_pack) ||
        !bev_->set_tensor_address("occ_logits", logits) ||
        !bev_->enqueue(stream))
      return false;
  }
  output->logits = logits;
  output->logits_elements = kLogitsElements;
  return true;
}

float const* OccPipeline::logits_device() const { return impl_->logits; }
std::size_t OccPipeline::logits_elements() const { return kLogitsElements; }

std::string OccPipeline::status_summary() const {
  std::ostringstream oss;
  oss << "backbone=" << (has_backbone() ? "yes" : "no")
      << " stereo_ref=" << (has_stereo_ref() ? "yes" : "no")
      << " depthnet_cnn=" << (has_depthnet() ? "yes" : "no")
      << " voxel_pool=" << (has_voxel_pool() ? "yes" : "no")
      << " pre_process=" << (has_preprocess() ? "yes" : "no")
      << " bev=" << (has_bev() ? "yes" : "no")
      << " e2e_occ=" << (full_pipeline_ready() ? "ready" : "false");
  return oss.str();
}

}  // namespace occudeploy
