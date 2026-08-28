#pragma once

// Synchronized six-camera frame group for the ROS2 occupancy node.
// Camera order matches BEVDet / hybrid_io jpeg_paths key-frame layout:
//   FRONT_LEFT, FRONT, FRONT_RIGHT, BACK_LEFT, BACK, BACK_RIGHT

#include <array>
#include <cstddef>
#include <memory>

#include <rclcpp/time.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>

namespace occu_deploy_ros {

constexpr std::size_t kNumCameras = 6;

inline constexpr const char* kDefaultCameraTopics[kNumCameras] = {
    "/cam_front_left/compressed",  "/cam_front/compressed",
    "/cam_front_right/compressed", "/cam_back_left/compressed",
    "/cam_back/compressed",        "/cam_back_right/compressed",
};

struct FrameGroup {
  rclcpp::Time stamp{};
  std::array<sensor_msgs::msg::CompressedImage::ConstSharedPtr, kNumCameras>
      images{};

  bool complete() const {
    for (auto const& img : images) {
      if (!img) return false;
    }
    return true;
  }
};

}  // namespace occu_deploy_ros
