#pragma once

// Load a hybrid_io frame dump into OccPipeline::PreparedOccInput.
// Frame layout matches runtime/apps/occu_infer_e2e.cpp (key=0, adj=1, extra=2).

#include "occu_deploy_ros/frame_group.hpp"
#include "occudeploy/pipeline.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace occu_deploy_ros {

struct HybridFrameBuffers {
  // Owns device memory for one prepared sample.
  std::array<void*, 3> images{};
  std::array<void*, 3> sensor{};
  std::array<void*, 3> intrinsics{};
  std::array<void*, 3> post_rots{};
  std::array<void*, 3> post_trans{};
  std::array<void*, 3> mlp{};
  std::array<void*, 2> curr_to_adj{};
  void* bda{nullptr};
  void* frustum{nullptr};
  void* cv_frustum{nullptr};

  HybridFrameBuffers() = default;
  HybridFrameBuffers(HybridFrameBuffers const&) = delete;
  HybridFrameBuffers& operator=(HybridFrameBuffers const&) = delete;
  HybridFrameBuffers(HybridFrameBuffers&&) noexcept;
  HybridFrameBuffers& operator=(HybridFrameBuffers&&) noexcept;
  ~HybridFrameBuffers();

  void release();
};

struct HybridFrameBundle {
  HybridFrameBuffers buffers;
  occudeploy::PreparedOccInput view{};
};

// Upload geometry tensors from frame/inputs (+ optional shared frustum).
// Images: prefer images_frame_*.bin; else decode JPEG via jpeg_paths.txt.
bool loadHybridFrame(std::string const& frame_dir,
                     std::string const& shared_dir,
                     HybridFrameBundle* out, std::string* error);

// Load calib/geometry only and reserve empty image device buffers.
bool loadHybridGeometry(std::string const& frame_dir,
                        std::string const& shared_dir,
                        HybridFrameBundle* out, std::string* error);

// Decode 3×6 ROS CompressedImage packs into reserved image buffers.
// packs[0]=key, packs[1]=adj, packs[2]=extra (matches OccPipeline).
bool fillImagesFromFrameGroups(
    std::array<FrameGroup, 3> const& packs, HybridFrameBundle* bundle,
    std::string* error);

// Argmax over logits [X*Y*Z, C=18] → class indices [X*Y*Z].
bool argmaxLogitsDevice(float const* logits_device, std::size_t elements,
                        std::vector<uint8_t>* classes_host,
                        std::string* error);

}  // namespace occu_deploy_ros
