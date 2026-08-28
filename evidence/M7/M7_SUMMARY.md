# M7 — ROS2 live + hybrid_io OccPipeline（完成）

日期：2026-08-06

## 范围

| 项 | 状态 |
|---|---|
| F1 OccPipeline 接入（`main_ref_depthnet`） | **完成** |
| F2 rosbag 确定性回放 + 真实 OccupancyGrid/PointCloud2 | **完成** |
| F3 QoS / capacity-1 过期覆盖短时稳定性 | **完成**（高倍速回放） |
| 纯 Camera 三帧在线（`input_mode=ros_jpeg`） | **完成**（图像来自 ROS JPEG；标定仍用 hybrid_io） |
| 30 min RSS/GPU 内存曲线 | **完成** |

## 架构要点

- `input_mode=hybrid_io`：三帧图像+标定均从 `export/hybrid_io/frame_XXXX` 加载
- `input_mode=ros_jpeg`：bag 发 3×6 CompressedImage → 软同步缓冲 → JPEG decode/CUDA preprocess；标定仍从同号 dump
- `hybrid_trigger=frame_index`（默认）：`/occu_deploy/hybrid_frame_index` 触发推理
- 默认 `enable_inference=false`；推理需 `-DOCCUDEPLOY_WITH_RUNTIME=ON`

## 验收命令

```bash
bash benchmarks/scripts/accept_m7.sh --scaffold
bash benchmarks/scripts/accept_m7.sh --smoke
bash benchmarks/scripts/accept_m7.sh --full
bash benchmarks/scripts/m7_memory_soak.sh 1800
bash benchmarks/scripts/m7_ros_jpeg_smoke.sh
```

## 证据锚点

| 模式 | 目录 | 关键数字 |
|---|---|---|
| scaffold | `scaffold_20260806_100451/` | 无 GPU 接线通过 |
| smoke | `smoke_20260806_132950/` | `infer_ok=8` |
| full | `full_20260806_133014/` | `infer_ok=22`；`cam_q_overwritten=5` |
| soak 30min | `soak_1800s_20260806_141510/` | `infer_ok=3478`；`infer_fail=0`；RSS Δ≈164MB；`leak_suspect=false` |
| ros_jpeg | `ros_jpeg_smoke_20260806_145604/` | `infer_ok_ros_jpeg=7` |
| bag | `bags/hybrid_f1_8_latest` / `bags/hybrid_all_f1_8_latest` | key-only / 3-pack |

## 表述边界

- **可陈述**：ROS2 live + OccPipeline；hybrid_io 与 ros_jpeg（ROS 图像路径）均已通过基本验证；30 min 短长时间稳定性无泄漏判定
- **不应陈述**：标定完全来自 CameraInfo/TF（仍依赖 hybrid dump）；Jetson 实测；60 min+ 更长时间稳定性
