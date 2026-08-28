# M7 scaffold（历史切片）

日期：2026-08-06（上午）

> **后续状态**：同日下午已完成 F1/F2/F3。请以 [`M7_SUMMARY.md`](./M7_SUMMARY.md) 为准。  
> 本文件仅保留无 GPU 接线骨架的历史说明。

## 当时范围

只交付 ROS2 **接线与工程化骨架**，不做 engine 加载 / live 基本验证。

## 当时产物

| 项 | 路径 |
|---|---|
| 节点骨架 | `ros2/occu_deploy_ros/src/occupancy_node.cpp` |
| OccupancyGrid / PointCloud2 转换 | `include/occu_deploy_ros/voxel_msgs.hpp` |
| rosbag 工具 | `scripts/m7_build_rosbag.py` |
| 无 GPU 验收 | `benchmarks/scripts/accept_m7.sh --scaffold` |
| 证据 | `evidence/M7/scaffold_20260806_100451/` |
