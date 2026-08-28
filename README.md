# OccuDeploy

基于 BEVDet / BEVPoolV2 的多相机 3D Occupancy 推理部署：TensorRT、CUDA、C++ Runtime 与 ROS2 Humble。

- 桌面主线：RTX 4090（Ubuntu 22.04，TensorRT 11.x）完成可复现的精度与延迟评测，并接入 ROS2
- 边缘：Jetson Orin NX 16GB Super（TensorRT 10.7）完成目标机 Engine 重建与 Occupancy 精度闭环
- 工程约束：CMake 同时编译 `sm_87`（Orin）与 `sm_89`（Ada）；INT8 与 FP16 纳入评测；engine 按设备本地重建，不跨机复用

文档中的数值对应 `evidence/` 下的日志与复现命令。数据集、权重与 `*.engine` 不随仓库分发。

公开仓库：<https://github.com/WaldenPursuer/OccuDeploy>

## 里程碑

| 里程碑 | 内容 | 状态 |
|---|---|---|
| M0–M2 | 环境、BEVPool CUDA、TensorRT `IPluginV3` | 完成 |
| M3 | 官方权重 + Occ3D，val mIoU **37.28** / 6019 | 完成（`evidence/M3/`） |
| M4 | 分段 ONNX 导出与数值对照 | 完成（`evidence/M4/`） |
| M5 | C++ Runtime 全链路、soak、Nsight | 完成（`evidence/M5/`） |
| M6 | 分段 INT8（非全模型） | 完成：相对同链 FP16，mIoU drop=0.0704，L0 p50 +6.24%（`evidence/M6/`） |
| M7 | ROS2 节点与 rosbag 回放 | 完成（`evidence/M7/`） |
| M8 | GitHub、CI、Docker、上游 issue | 完成（`evidence/M8/`） |
| M9 | Orin NX 16GB Super | 完成目标机重建与精度闭环；见 [`evidence/M9/M9_SUMMARY.md`](evidence/M9/M9_SUMMARY.md) |

## 快速开始（无数据集）

```bash
bash scripts/fetch_third_party.sh   # BEVDet @ f71858d，TensorRT OSS release/11.1
bash benchmarks/scripts/ci_host_unit.sh
# 或
docker build --target cpu-ci -t occudeploy:cpu-ci .
```

含数据与 GPU 的步骤见 [`docs/reproduce.md`](docs/reproduce.md)。

## 上游相关

Camera-only Occupancy 评测说明：[`docs/upstream/bevdet_camonly_occupancy.md`](docs/upstream/bevdet_camonly_occupancy.md)  
BEVDet issue：https://github.com/HuangJunJie2017/BEVDet/issues/388

## 许可证

MIT；第三方与数据声明见 `NOTICE`。
