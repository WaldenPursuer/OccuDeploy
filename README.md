# OccuDeploy

Camera-only 3D Occupancy 部署：BEVDet / BEVPoolV2 → 分段 TensorRT + CUDA C++ Runtime → ROS2 Humble。

公开仓库：<https://github.com/WaldenPursuer/OccuDeploy>

本仓库提供 **M0–M9 代码闭环**（环境、插件、导出、Runtime、分段 INT8、ROS2、Orin 板端脚本与摘要）。**不包含**数据集、官方权重、`*.engine` / `*.plan`、大体量 `export/` 与 rosbag。第三方源码用脚本按固定版本拉取；engine 必须在目标 GPU 与 TensorRT 版本上重建，禁止跨机拷贝。

## 环境

| | 桌面（M0–M8） | 板端（M9） |
|---|---|---|
| 硬件 | RTX 4090 24 GB（sm_89） | Jetson Orin NX 16GB Super（sm_87） |
| 系统 | Ubuntu 22.04 | L4T R36.4.7 / JetPack 6.2+ |
| CUDA | `/usr/local/cuda-12.4`（勿用 apt 默认 nvcc 11.5） | CUDA 12.6（JetPack） |
| TensorRT | pip **11.2.x** + OSS 头文件 `release/11.1` | 系统 **10.7.0** |
| ROS2 | Humble（apt） | 本仓板端主线未做 bag 回放 |
| Python | conda `occudeploy`（3.10 + torch cu124） | 板端 `.venv` + 系统 TRT |

另需独立 conda 环境 `bevdet`（Python 3.8 + PyTorch 1.10+cu113 + MMCV）做 M3 官方权重复现与 M4 PyTorch↔ORT。两个环境不可混用，见 [`docs/bevdet_env.md`](docs/bevdet_env.md)。

CMake 同时面向 `sm_87` 与 `sm_89`。预设：

```bash
cmake --preset x86-release && cmake --build --preset x86-release
# Orin 上：
cmake --preset jetson-release && cmake --build --preset jetson-release
```

TensorRT C++：`TENSORRT_INCLUDE_DIR` 指向 OSS `include`，`TENSORRT_LIB_DIR` 指向 pip/`tensorrt_libs` 或 JetPack 系统库。

## 配置

- 模型：BEVDet-Occ R50 4D-Stereo **384×704**，输出体素 `[200,200,16,18]`。
- 生产量化：`main_ref_depthnet`（图像 encoder / stereo_ref / DepthNet 为 INT8；VoxelPool 为浮点）。**不是全模型 INT8**。
- 桌面 BEV/Occ：FP16。Orin 上该段 FP16 会溢出，回退 **FP32**。
- 输入：nuScenes 六相机三帧；标定当前来自 `hybrid_io` dump。
- 验收入口：`benchmarks/scripts/accept_m0.sh` … `accept_m9.sh`。无 GPU 主机检查：`benchmarks/scripts/ci_host_unit.sh`。

## 仓库布局

| 路径 | 内容 |
|---|---|
| `plugins/voxel_pool_v3/` | BEVPoolV2 CUDA + TensorRT `IPluginV3` |
| `runtime/` | C++17 `OccPipeline`、几何/代价体、JPEG 预处理 |
| `export/` | 分段 ONNX / QDQ 脚本（大产物不入库） |
| `quantization/` | INT8 profile 定义 |
| `ros2/occu_deploy_ros/` | Humble 节点、launch、RViz |
| `scripts/`、`benchmarks/scripts/` | M3–M9 导出、量化、评测、板端重建 |
| `configs/` | 相机 Occupancy 配置与 Orin 平台 JSON |
| `docs/reproduce.md` | 含数据时的逐步复现 |
| `evidence/M0`–`M9` | 本机摘要日志与 JSON（非原始数据） |

## 无数据集检查

```bash
bash scripts/fetch_third_party.sh   # BEVDet @ f71858d；TensorRT OSS release/11.1
bash benchmarks/scripts/ci_host_unit.sh
# 或
docker build --target cpu-ci -t occudeploy:cpu-ci .
```

GitHub Actions 只跑上述主机检查（含 Docker `cpu-ci`），**不含** TensorRT / ROS2 / GPU 全链。

## 本机复现（需数据与 GPU）

数据与权重放到 `data/`（已 gitignore）。获取与解压：`scripts/m3_extract_assets.sh`（先 `--check`）。完整 6019 帧需 `--include-trainval-images`。逐步命令见 [`docs/reproduce.md`](docs/reproduce.md)。

```bash
bash benchmarks/scripts/accept_m0.sh   # 工具链
bash benchmarks/scripts/accept_m1.sh   # BEVPool golden
bash benchmarks/scripts/accept_m2.sh   # PluginV3
# M3：bevdet 环境 + 官方权重，val mIoU
bash benchmarks/scripts/accept_m4.sh   # 分段 ONNX / engine
bash benchmarks/scripts/accept_m5.sh   # C++ 全链
bash benchmarks/scripts/accept_m6.sh   # 分段 INT8
bash benchmarks/scripts/accept_m7.sh --smoke   # ROS2
```

## Jetson

在 **Orin 本机** 构建并重建 engine，不要拷贝 4090 的 `.engine`。

```bash
cmake --preset jetson-release
bash scripts/m9_rebuild_engines.sh
bash benchmarks/scripts/accept_m9.sh --scaffold   # 主机也可跑 scaffold
```

`accept_m9.sh --full` 因 ctest 路径问题不作为一键入口，板端按指南分步评测。结论见 [`evidence/M9/M9_SUMMARY.md`](evidence/M9/M9_SUMMARY.md)。

## 注意事项

1. **Engine 与设备绑定。** 4090（TRT 11 / sm_89）的 plan 不能用于 Orin（TRT 10.7 / sm_87）。
2. **两个 Python 环境。** `bevdet` 只做官方 PyTorch 参考；`occudeploy` 做插件、TRT 与 C++。
3. **JPEG 相对路径。** 评测命令在仓库根目录执行，图像相对 `data/occ3d/...`。
4. **任务闸门是 Occ3D mIoU。** logits 出现 NaN/Inf 即失败，不要用关掉对拍来“过闸”。
5. **Orin 保真配置不是 300 ms 档。** BEV/Occ 回退 FP32 后 val_dev256 mIoU 约 36.0；25W / MAXN L0 约 1752 / 1560 ms，由 3D BEV 与 4D 几何主导。
6. **桌面数字不要写成板端。** 4090：FP32 mIoU 37.28 / 6019；分段 INT8 相对同链 FP16 drop 0.0704，L0 p50 28.74→26.95 ms。
7. **ROS2 标定仍来自 dump。** 未订 CameraInfo / TF / Odometry；无真实相机 NVMM。
8. **许可证。** 代码 MIT；nuScenes 为 CC BY-NC-SA 4.0。第三方与数据声明见 `NOTICE`。

## 里程碑

| 里程碑 | 内容 | 状态 |
|---|---|---|
| M0–M2 | CUDA / CMake、BEVPool、`IPluginV3` | 完成 |
| M3 | 官方权重 + Occ3D，val mIoU **37.28** / 6019 | 完成（`evidence/M3/`） |
| M4 | 分段 ONNX 与数值对照 | 完成（`evidence/M4/`） |
| M5 | C++ 全链、soak、Nsight | 完成（`evidence/M5/`） |
| M6 | 分段 INT8 `main_ref_depthnet` | 完成（`evidence/M6/`） |
| M7 | ROS2 节点与 rosbag 回放 | 完成（`evidence/M7/`） |
| M8 | CI、Docker、上游 issue | 完成（`evidence/M8/`） |
| M9 | Orin 目标机重建与精度闭环 | 完成（`evidence/M9/`） |

Camera-only Occupancy 评测说明：[`docs/upstream/bevdet_camonly_occupancy.md`](docs/upstream/bevdet_camonly_occupancy.md)。上游：https://github.com/HuangJunJie2017/BEVDet/issues/388

## 许可证

MIT。
