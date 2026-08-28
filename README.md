# OccuDeploy

多相机 3D Occupancy 推理部署：分段 TensorRT、自定义 CUDA 算子、C++ Runtime、ROS2 Humble。

公开仓库：<https://github.com/WaldenPursuer/OccuDeploy>

本仓库只发布实现与构建配置。权重、数据集、序列化 engine 以及评测记录不入库；engine 须在目标 GPU 与 TensorRT 版本上重建。

## 项目配置

| 项 | 选择 |
|---|---|
| 网络 | BEVDet-Occ ResNet-50，4D 立体深度，输入分辨率 384×704 |
| 输出 | 语义 Occupancy 体素，网格 200×200×16，类别维 18 |
| 量化 | 生产 profile `main_ref_depthnet`：图像 encoder、stereo 参考支路、DepthNet 为 INT8；VoxelPool 与 BEV/Occ 为浮点 |
| 桌面精度 | BEV/Occ 使用 FP16 |
| 板端精度 | BEV/Occ 在 TensorRT 10 上使用 FP32（该段不走 FP16） |
| CUDA 架构 | 同时生成 `sm_87`（Orin）与 `sm_89`（Ada）；Jetson 预设仅 `sm_87` |
| Engine | 按设备本地构建，不跨 GPU / TensorRT 版本复用 plan |
| 中间件 | ROS2 Humble 节点发布 Occupancy grid / 点云 |

Python 分两套环境，不可混用：

- `bevdet`：上游 PyTorch 参考图（Python 3.8、PyTorch 1.10+cu113、MMCV 1.5.3）
- `occudeploy`：插件、ONNX/TRT 构建与 Runtime（Python 3.10、PyTorch cu124、TensorRT 11.x pip）

```bash
cmake --preset x86-release && cmake --build --preset x86-release
# Jetson：
cmake --preset jetson-release && cmake --build --preset jetson-release
```

TensorRT C++：`TENSORRT_INCLUDE_DIR` 指向 [TensorRT OSS](https://github.com/NVIDIA/TensorRT) `include`（桌面用 `release/11.1`），`TENSORRT_LIB_DIR` 指向 pip 库或 JetPack 系统库。固定第三方：`bash scripts/fetch_third_party.sh`（BEVDet commit `f71858d`）。

## 推理框架

图按动态几何与自定义规约切开，多 engine 串联，由 `OccPipeline` 在同一 CUDA stream 上调度。三帧时序状态机为 `extra_ref → adj0 → key`。

```text
JPEG / 预解码 RGB
        │
        ▼
CUDA resize / crop / normalize（FP16 NCHW）
        │
        ▼
TRT stereo_ref ──┐
TRT 双输出图像 encoder（当前帧 + 参考帧）
        │
        ▼
CUDA 立体代价体 + 相机几何 + CUB ranks
        │
        ▼
TRT DepthNet ── 动态 (P,I) VoxelPool（IPluginV3）×2
        │
        ▼
TRT pre_process（双帧通道拼接）
        │
        ▼
TRT 3D BEV encoder + Occupancy head
        │
        ▼
argmax → uint8 200×200×16
```

`EngineRunner` 管理 optimization profile、动态 shape 与 device buffer 池；`infer()` 热路径不分配显存。延迟分层（同一计时器）：L0 为 device tensor→logits，L1 含 H2D 与 CUDA 预处理，L2 含 JPEG 解码。

ROS2 节点在 worker 线程调用同一 `OccPipeline`，主执行器做组帧与发布；输入可为内部 dump 或压缩图话题。标定与位姿由 host 几何模块消费，不进入 ONNX。

## 算子设计

**BEVPoolV2（VoxelPool）**  
七输入 plugin（`IPluginV3`）：特征、depth、ranks、区间。提供 atomic 与 interval-segment 两种 CUDA kernel，累加在 FP32 中完成。`(P,I)` 为动态维，由 host 在每帧 ranks 之后设置。

**立体 DepthNet**  
代价体的 `gen_grid` / `grid_sample` 留在 CUDA host 侧（位姿相关、非静态 ONNX）。DepthNet 主体为 Conv/BN/ReLU/SE/ASPP，导出为 TRT；输入通道为图像特征维与代价体维之和，禁止用 `stereo_metas=None` 导出成缺通道图。

**几何与 ranks**  
视锥投影、interval 压缩、排序与扫描使用预分配 CUB；输出 ranks 供 VoxelPool 消费。

**分段 INT8**  
仅对激活分布适合 per-tensor 量化的图像侧子图插入 Q/DQ。BEV 预处理与 Occupancy 3D 卷积保留浮点，避免稀疏长尾被 MinMax scale 压成零。

**板端 BEV**  
Orin（TensorRT 10.7）上 Occupancy 段 FP16 会出现非有限值，该段改为真 FP32 plan；图像侧 INT8 仍按 `main_ref_depthnet` 构建。

## 目录

| 路径 | 作用 |
|---|---|
| `plugins/voxel_pool_v3/` | BEVPool CUDA 与 TensorRT 插件 |
| `runtime/` | `OccPipeline`、几何、代价体、预处理 |
| `export/insert_plugin_node.py` | 契约 ONNX 插入 plugin 节点 |
| `quantization/m6_profiles.json` | 分段 INT8 节点集合 |
| `ros2/occu_deploy_ros/` | Humble 节点与 launch |
| `configs/` | Occupancy 网络配置与 Orin 平台描述 |
| `scripts/` | 导出、组 engine、板端重建 |
| `docs/operators.md` | 导出边界与 host/TRT 分工 |

无 GPU 语法检查：

```bash
bash scripts/fetch_third_party.sh
bash benchmarks/scripts/ci_host_unit.sh
```

## 许可证

MIT。第三方声明见 `NOTICE`。本仓库不分发数据集与 checkpoint。
