# 复现指南

## 本机基线（M0）

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090 24 GB（sm_89） |
| 驱动 | 580.159.03（CUDA 13.0 runtime 能力） |
| CUDA toolkit | /usr/local/cuda-12.4（**勿用 apt 默认 nvcc 11.5**） |
| 系统 | Ubuntu 22.04.5 原生，64 GB 内存 / 32 核 |
| ROS2 | Humble（apt 版） |
| Python | conda 环境 `occudeploy`（python 3.10 + torch cu124 + tensorrt pip wheel） |

创建 Python 环境：

```bash
conda create -y -n occudeploy python=3.10
conda run -n occudeploy pip install torch --index-url https://download.pytorch.org/whl/cu124
conda run -n occudeploy pip install numpy onnx tensorrt-cu12
```

采集环境与编译/测试证据（M0）：

```bash
bash benchmarks/scripts/accept_m0.sh
```

脚本采集 `nvidia-smi`、`nvcc`、conda package export、torch/TensorRT/ONNX
版本，并执行 CMake configure/build/CTest；产物和 SHA256 manifest 写入
`evidence/M0/`。

TensorRT C++ 头文件（pip wheel 只带 .so）：从 [NVIDIA/TensorRT](https://github.com/NVIDIA/TensorRT)
OSS 检出与 pip 版本同主版本的分支，`export TENSORRT_INCLUDE_DIR=<oss>/include`，
`TENSORRT_LIB_DIR` 指向 conda env 内 `tensorrt_libs` 目录。

## M1：BEVPoolV2 golden + CUDA kernel 验收

```bash
bash benchmarks/scripts/accept_m1.sh   # 脚本串联：golden → build → ctest → bench → evidence
```

分步等价命令见 README“快速开始”。验收产物写入 `evidence/M1/`，
包含 ctest 输出、benchmark JSON 与所有输入文件的 SHA256。

### 已知限制

- M1 的 rank/interval 是确定性随机生成，覆盖与真实投影同类的访存模式，
  但**不是真实 nuScenes 几何**；当时的 segment/atomic 相对性能结论已被
  M3/B6 的真实标定复测覆盖。当前真实几何结论是 atomic≈segment，见
  `evidence/M3/B6_REAL_GEOMETRY.md`。
- fp16 变体误差上界来自输入量化（本机实测 max_abs_err ≈ 7.3e-5，见 evidence），
  累加一律 fp32。

## M2：TensorRT VoxelPool plugin

```bash
bash benchmarks/scripts/accept_m2.sh
```

脚本在 `bevpool_nusc_like` 上构建并运行 segment kernel 的 fp32/fp16
TensorRT engine 集成测试，证据写入 `evidence/M2/`。历史
`evidence/M2_trt_plugin_nusc_like_{fp32,fp16}.json` 是早期根证据，保留不删除。

## M3：真实 mIoU + 真实几何复测

`bevdet` legacy 环境的固定版本和创建脚本见 `docs/bevdet_env.md`。下载包只核查、
不解压：

```bash
bash scripts/m3_extract_assets.sh --check
```

实际解压需显式执行 `scripts/m3_extract_assets.sh`；完整 trainval 图像还需
`--include-trainval-images`。本次仓库完成不重新解压已有大数据。

```bash
# 全量 val mIoU（bevdet 环境）
conda activate bevdet && cd third_party/BEVDet
python tools/test.py configs/bevdet_occ/bevdet-occ-r50-4d-stereo-24e_384704_camonly.py \
  ../../data/checkpoints/bevdet_occ/bevdet-occ-r50-4d-stereo_384704-24e.pth --eval mIoU

# B6 真实几何 dump + atomic/segment bench
python ../../scripts/m3_b6_dump_real_geometry.py --num 32 --bench

# B7 显存
python ../../scripts/m3_b7_memory_profile.py --pytorch --num 8
```

本机实测 mIoU **37.28**/6019；真实几何下 atomic≈segment（详见 `evidence/M3/B6_REAL_GEOMETRY.md`）。

## M4：分段 ONNX

```bash
conda activate bevdet && cd third_party/BEVDet
python ../../scripts/m4_export_segments.py --out ../../export/artifacts
# 或单独缝合
python ../../export/insert_plugin_node.py --pool-only --dims 16,200,200 \
  --shape 1,6,88,24,44,32 --P 271918 --I 163771 \
  --out ../../export/artifacts/merged_voxelpool_contract.onnx
```

M4 的 `stereo_metas=None` DepthNet 尝试不是正确的 Stereo 导出形态；
准确边界见 `evidence/M4/unsupported_ops.md`。

统一验收入口默认采用 quick 模式，不重跑模型加载、PT↔ORT 或 engine build：

```bash
bash benchmarks/scripts/accept_m4.sh          # 等同 --quick
bash benchmarks/scripts/accept_m4.sh --full   # bevdet PT↔ORT，再切 occudeploy align/build
```

quick 会对现有 ONNX 执行 checker，并对本地 engine 做反序列化 smoke，结果写入
`evidence/M4/audit/<timestamp>/`。M4 采用**参考阈值**策略：PT↔ORT（1e-4）与真实几何
VoxelPool 是强制阈值且已通过；普通段 ORT↔TRT 在随机输入上约 1e-2，必须在真实中间
激活上复核后才能收紧，不能把当前随机输入差异写成最终精度结论。

## M5：完整 C++/CUDA/TRT Occupancy 链

```bash
# Phase A：九帧真实 val golden、JPEG/标定契约、完整 ONNX 导出
conda activate bevdet && cd third_party/BEVDet
python ../../scripts/m5_hybrid_occ_pipeline.py --num 9

# 构建严格 FP32 固定段和单个动态 P/I VoxelPool engine
conda activate occudeploy && cd ../..
python scripts/validate_m5_contract.py
python scripts/build_m5_full_engines.py
python scripts/build_dynamic_voxel_pool.py

# 构建 Runtime
cmake --preset x86-release
cmake --build --preset x86-release -j

# 八个非退化帧（frame 1–8）C++ E2E 数值 + L0/L1/L2
./build/x86-release/runtime/occu_infer_e2e \
  --dump-dir export/hybrid_io --engines-dir export/engines \
  --plugin build/x86-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so \
  --start-frame 1 --frames 8 --iterations 20 --input-iterations 3 \
  --json evidence/M5/cpp_e2e.json

# CUDA geometry 强制阈值（8 帧/16 次 view transform）
for frame in export/hybrid_io/frame_000{1..8}; do
  ./build/x86-release/runtime/occu_geometry_validate "$frame"
done

# 统一验收脚本；full 额外执行 30 分钟全链 soak 和 Nsight Systems NVTX
bash benchmarks/scripts/accept_m5.sh --quick
bash benchmarks/scripts/accept_m5.sh --full
```

完整链包含 CUDA cost volume、CUB ranks、动态 VoxelPool、三帧状态机、
libjpeg/CUDA preprocess 和 TensorRT 各模型段。首个 val sample 的历史帧被数据集
复制，identity cost-volume 对 `grid_sample` 的 ±1 边界逐 ulp 扰动极敏感；
validator 将该单例单独报告，非退化 cost-volume 仍执行
max_abs≤1e-3/relative RMS≤5e-4 强制阈值。CUB ranks 以语义 tuple 差异≤10/约
54 万点约束浮点体素边界，并保留 raw array mismatch 供诊断。最终 8 帧强制阈值为
logits max_abs≤0.1、argmax mean/min≥0.998；当前实测分别为 0.072401、
0.99926/0.999102。RTX 4090 单计时器 L0/L1/L2 p50 为
56.4513/62.0985/126.34 ms；100 次预热后的 30 分钟 soak 共 29,811 iter，
前后半 p99 绝对漂移 0.375%，显存检查通过。

Nsight Compute D5 已通过临时 `sudo ncu --set full` 完成真实几何计数器采集，
未修改系统 profiling 权限。segment 相对 atomic 的 fp32/fp16 kernel duration
分别缩短约 20.3%/17.0%；原始报告和指标见
`evidence/M5/ncu_bevpool_segment_real.ncu-rep` 与 `NCU_BEVPOOL.md`。该收益仅限
BEVPool kernel，不外推为全链收益。

## M6：FP16 基图 + 选择性 Q/DQ INT8

```bash
# ORT CUDA 用于 FP16 QDQ 数值诊断；安装在 occudeploy conda 环境，不改系统包
conda run -n occudeploy python -m pip install onnxruntime-gpu==1.19.2

# 完整重建：64-scene 校准、强类型 engine、dev256、条件 QAT、full6019
bash benchmarks/scripts/accept_m6.sh --full

# 复用完整 evidence 执行代码构建与最终强制阈值
bash benchmarks/scripts/accept_m6.sh --quick
```

分步执行的核心入口：

```bash
conda run -n bevdet python scripts/m6_collect_calib.py \
  --split train \
  --ann data/nuscenes/bevdetv2-nuscenes_infos_train.pkl \
  --num 64 --sampling scene-stratified --seed 20260805 \
  --storage-dtype f16 --out export/m6_calib/train_stratified64

conda run -n occudeploy python scripts/m6_build_quant_engines.py \
  --variants minmax --segments main_encoder stereo_ref \
  --calib-manifest export/m6_calib/train_stratified64/manifest.json \
  --calib-samples 64 --quant-root export/m6_quant_rework \
  --engines-root export/engines_rework \
  --nodes-config quantization/m6_profiles.json --profile-name main_ref

conda run -n occudeploy python scripts/m6_validate_qdq.py \
  --manifest export/m6_calib/val_holdout8/manifest.json \
  --variant int8_minmax_n64 --samples 2 \
  --segments main_encoder stereo_ref \
  --quant-root export/m6_quant_rework \
  --engines-root export/engines_rework \
  --out evidence/M6/qdq_diagnostics_n64.json
```

协议先在固定 256 帧/150 scenes 的 val-dev 上筛选，再只对最终选用配置运行
6019 帧。最终 profile 为 main encoder + stereo ref + 节点回退后的 DepthNet
INT8，其余段 FP16；VoxelPool/CUDA geometry 不量化。6019 帧同链结果：

- FP16 mIoU=`36.5405`，L0 p50=`28.7442 ms`
- 分段 INT8 mIoU=`36.4701`，drop=`0.07035`
- INT8 L0 p50=`26.9503 ms`，改善=`6.2409%`
- Inspector：85 个 INT8 计算层

QAT 是条件分支：只有最佳 PTQ 在 dev256 上 drop>1.0 才执行。本次最佳 PTQ
drop=`-0.1068`，故按设计跳过，不能把历史 4 样本头部 QAT 写入生产配置。
完整边界与 per-class IoU 见 `evidence/M6/M6_SUMMARY.md`。

## M7：ROS2 live（hybrid_io + OccPipeline）

```bash
# 系统 Python + ROS2 Humble（勿在 conda env 内 colcon）
bash benchmarks/scripts/accept_m7.sh --scaffold   # 无 GPU
bash benchmarks/scripts/accept_m7.sh --smoke      # 需 GPU + main_ref_depthnet engines
bash benchmarks/scripts/accept_m7.sh --full       # + 高倍速 QoS
```

产物：

- 安装包 `install/occu_deploy_ros`（`-DOCCUDEPLOY_WITH_RUNTIME=ON` 时含推理）
- 确定性 bag（6 cams + `hybrid_frame_index`）：`evidence/M7/bags/hybrid_f1_8_latest`
- 总结：`evidence/M7/M7_SUMMARY.md`
- smoke / full：`evidence/M7/smoke_20260806_132950/`、`evidence/M7/full_20260806_133014/`

单独打 bag：

```bash
source /opt/ros/humble/setup.bash
python3 scripts/m7_build_rosbag.py \
  --dump-dir export/hybrid_io --start-frame 1 --frames 8 \
  --out evidence/M7/bags/hybrid_f1_8_manual
```

边界：`hybrid_io` 图像+标定均来自 dump；`ros_jpeg` 图像来自 ROS CompressedImage
（需 `--pack all` 的 3×6 bag），标定仍来自 dump。CameraInfo/TF 标定未实现。

30 min 内存曲线：`bash benchmarks/scripts/m7_memory_soak.sh 1800`
ros_jpeg 基本功能验证：`bash benchmarks/scripts/m7_ros_jpeg_smoke.sh`

## M8：开源 / CI / Docker

```bash
bash scripts/fetch_third_party.sh
bash benchmarks/scripts/ci_host_unit.sh
bash benchmarks/scripts/accept_m8.sh
docker build --target cpu-ci -t occudeploy:cpu-ci .
# GPU 开发镜像（需 nvidia-container-toolkit）
docker build --target runtime -t occudeploy:runtime .
```

GitHub Actions：`.github/workflows/ci.yml`（compileall + CPU golden + Docker cpu-ci）。
**不含** TensorRT/ROS2 GPU accept——那些仍走本机 `accept_m0`…`accept_m7`。

上游说明：`docs/upstream/bevdet_camonly_occupancy.md`。

## M9：Jetson Orin NX 16GB Super

**PC 仓职责**：`bash benchmarks/scripts/accept_m9.sh --scaffold` 验证 preset、平台探测与 tegrastats 解析。产物在 `evidence/M9/scaffold_*`。

**板端职责与实测**：见 [`evidence/M9/M9_SUMMARY.md`](../evidence/M9/M9_SUMMARY.md)。Orin NX 16GB Super 上完成目标机 Engine 重建；BEV/Occ FP16 溢出后回退 FP32，val_dev256 mIoU 为 36.0。25W / MAXN L0 p50 为 1752 ms / 1560 ms。`accept_m9.sh --full` 因 ctest 路径问题未作为一键入口，采用分步构建与评测。

4090 的 26.9503 ms / drop 0.0704 只作桌面对照，不外推为 Orin 实时指标。

## 不随 git 分发的工件

`.gitignore` 排除 `data/`、`*.engine`、`*.plan`、大体量 `export/`、第三方 clone、
rosbag `.db3` 与 Nsight 原始报告。nuScenes/Occ3D、权重和 TensorRT engine 不在
仓库中：前两者按 M3 recipe 本地准备，engine 按 M4/M5/M6 命令在目标 GPU 上重建。
历史 evidence 中的路径/大小只证明当次本机运行，不表示 plan 可移植。
