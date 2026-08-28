#pragma once

// CPU-side voxel → ROS message helpers (no CUDA / TensorRT).
// Occupancy volume layout: [X=200, Y=200, Z=16] class indices (uint8),
// matching BEVDet Occ3D grid (0.4 m, origin at (-40, -40)).

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <builtin_interfaces/msg/time.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

namespace occu_deploy_ros {

struct OccGridSpec {
  int x{200};
  int y{200};
  int z{16};
  float resolution{0.4f};
  float origin_x{-40.0f};
  float origin_y{-40.0f};
  // Free / unknown / occupied mapping for OccupancyGrid int8 cells.
  int8_t free_value{0};
  int8_t occupied_value{100};
  int8_t unknown_value{-1};
  // Class id treated as free (BEVDet Occ often uses 17 = free).
  uint8_t free_class{17};
  uint8_t unknown_class{255};
};

inline std::size_t voxelIndex(OccGridSpec const& spec, int xi, int yi, int zi) {
  return static_cast<std::size_t>((xi * spec.y + yi) * spec.z + zi);
}

// Project one Z slice (or max-pool occupied across Z if z_slice < 0) to
// nav_msgs/OccupancyGrid for RViz2D.
inline nav_msgs::msg::OccupancyGrid makeOccupancyGrid(
    uint8_t const* voxels, OccGridSpec const& spec,
    builtin_interfaces::msg::Time const& stamp, std::string const& frame_id,
    int z_slice) {
  nav_msgs::msg::OccupancyGrid grid;
  grid.header.stamp = stamp;
  grid.header.frame_id = frame_id;
  grid.info.resolution = spec.resolution;
  grid.info.width = static_cast<uint32_t>(spec.x);
  grid.info.height = static_cast<uint32_t>(spec.y);
  grid.info.origin.position.x = spec.origin_x;
  grid.info.origin.position.y = spec.origin_y;
  grid.info.origin.orientation.w = 1.0;
  grid.data.assign(static_cast<std::size_t>(spec.x * spec.y),
                   spec.unknown_value);

  if (!voxels) return grid;

  for (int xi = 0; xi < spec.x; ++xi) {
    for (int yi = 0; yi < spec.y; ++yi) {
      int8_t cell = spec.free_value;
      if (z_slice >= 0) {
        int const zi = std::min(std::max(z_slice, 0), spec.z - 1);
        uint8_t const cls = voxels[voxelIndex(spec, xi, yi, zi)];
        if (cls == spec.unknown_class)
          cell = spec.unknown_value;
        else if (cls != spec.free_class)
          cell = spec.occupied_value;
      } else {
        bool any_occ = false;
        bool any_known = false;
        for (int zi = 0; zi < spec.z; ++zi) {
          uint8_t const cls = voxels[voxelIndex(spec, xi, yi, zi)];
          if (cls == spec.unknown_class) continue;
          any_known = true;
          if (cls != spec.free_class) {
            any_occ = true;
            break;
          }
        }
        if (!any_known)
          cell = spec.unknown_value;
        else if (any_occ)
          cell = spec.occupied_value;
      }
      // OccupancyGrid is row-major: index = y * width + x
      grid.data[static_cast<std::size_t>(yi * spec.x + xi)] = cell;
    }
  }
  return grid;
}

// Emit occupied voxels as XYZ (+ optional intensity=class) PointCloud2.
inline sensor_msgs::msg::PointCloud2 makeOccupancyCloud(
    uint8_t const* voxels, OccGridSpec const& spec,
    builtin_interfaces::msg::Time const& stamp, std::string const& frame_id) {
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header.stamp = stamp;
  cloud.header.frame_id = frame_id;
  cloud.height = 1;
  cloud.is_dense = false;

  sensor_msgs::PointCloud2Modifier modifier(cloud);
  modifier.setPointCloud2Fields(
      4, "x", 1, sensor_msgs::msg::PointField::FLOAT32, "y", 1,
      sensor_msgs::msg::PointField::FLOAT32, "z", 1,
      sensor_msgs::msg::PointField::FLOAT32, "intensity", 1,
      sensor_msgs::msg::PointField::FLOAT32);

  if (!voxels) {
    modifier.resize(0);
    return cloud;
  }

  std::vector<std::array<float, 4>> points;
  points.reserve(static_cast<std::size_t>(spec.x * spec.y));
  for (int xi = 0; xi < spec.x; ++xi) {
    for (int yi = 0; yi < spec.y; ++yi) {
      for (int zi = 0; zi < spec.z; ++zi) {
        uint8_t const cls = voxels[voxelIndex(spec, xi, yi, zi)];
        if (cls == spec.free_class || cls == spec.unknown_class) continue;
        float const x =
            spec.origin_x + (static_cast<float>(xi) + 0.5f) * spec.resolution;
        float const y =
            spec.origin_y + (static_cast<float>(yi) + 0.5f) * spec.resolution;
        float const z = (static_cast<float>(zi) + 0.5f) * spec.resolution;
        points.push_back({x, y, z, static_cast<float>(cls)});
      }
    }
  }

  modifier.resize(points.size());
  sensor_msgs::PointCloud2Iterator<float> iter_x(cloud, "x");
  sensor_msgs::PointCloud2Iterator<float> iter_y(cloud, "y");
  sensor_msgs::PointCloud2Iterator<float> iter_z(cloud, "z");
  sensor_msgs::PointCloud2Iterator<float> iter_i(cloud, "intensity");
  for (auto const& p : points) {
    *iter_x = p[0];
    *iter_y = p[1];
    *iter_z = p[2];
    *iter_i = p[3];
    ++iter_x;
    ++iter_y;
    ++iter_z;
    ++iter_i;
  }
  return cloud;
}

inline nav_msgs::msg::OccupancyGrid makePlaceholderGrid(
    builtin_interfaces::msg::Time const& stamp, std::string const& frame_id,
    OccGridSpec const& spec = {}) {
  return makeOccupancyGrid(nullptr, spec, stamp, frame_id, /*z_slice=*/0);
}

}  // namespace occu_deploy_ros
