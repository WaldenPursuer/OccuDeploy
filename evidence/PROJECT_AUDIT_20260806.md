# OccuDeploy 项目审查与清理记录（2026-08-06 快照）

> 审查范围（**当日**）：M0–M9 完成度 · 运行错误与修复 · 指标未达标分析 · 磁盘清理  
> 进度主文档仍以 `/home/q/test/LOG/规划.md` 为准。  
> **2026-08-28 覆盖**：M8 已完成且仓库已公开（https://github.com/WaldenPursuer/OccuDeploy）；M9 在 Orin NX 16GB Super 完成精度闭环（BEV/Occ 回退 FP32，val_dev256 mIoU 36.0），结论见 [`evidence/M9/M9_SUMMARY.md`](M9/M9_SUMMARY.md)。下表 M8/M9 行为 **2026-08-06 当日状态**，不是当前状态。

---

## 1. M0–M9 完成度一览

| ID | 名称 | 状态 | 关键证据 | 备注 |
|---|---|---|---|---|
| **M0** | 环境落地 | **完成** | `evidence/M0/` | CUDA 12.4 / TRT 11.2.1 / conda / CMake `sm_87;89` |
| **M1** | BEVPool CUDA + golden | **完成** | `evidence/M1/` | 合成几何结论已被 M3/M5 真实几何覆盖 |
| **M2** | TRT IPluginV3 VoxelPool | **完成** | `evidence/M2/` | fp32 err≈3e-8；fp16≈7.3e-5 |
| **M3** | 真实数据 + FP32 mIoU | **完成** | `evidence/M3/val_miou_camonly.log` | mIoU **37.28**/6019；B6/B7 完成 |
| **M4** | 分段 ONNX + engine 对齐 | **完成** | `evidence/M4/M4_SUMMARY.md` | PT↔ORT PASS；DepthNet 旧失败属导出形态错误 |
| **M5** | C++ Runtime 全链 | **完成** | `evidence/M5/M5_SUMMARY.md` | E2E + 30min soak + NCU/nsys |
| **M6** | 分段 INT8 | **完成** | `evidence/M6/M6_SUMMARY.md` / `M6_INT8_FINAL.json` | 最终配置 `main_ref_depthnet`；非全模型 INT8 |
| **M7** | ROS2 live + bag | **完成** | `evidence/M7/M7_SUMMARY.md` | hybrid_io + ros_jpeg + 30min 内存曲线 |
| **M8** | GitHub / CI / Docker / PR | **未开始**（当日） | — | 下一步主线；**当日后已完成，仓库已公开** |
| **M9** | Jetson 板端实测 | **硬件阻塞**（当日） | — | 板卡未购；B7 倾向 Nano 8GB。**2026-08-27 已在 16GB Super 实测** |

**不宜写入成果的表述**（2026-08-06 当日）

- 全模型 INT8 / **当日尚未发生的** Jetson 功耗温控实测（**2026-08-28 已测**，见 [`M9/M9_SUMMARY.md`](M9/M9_SUMMARY.md)）
- CameraInfo/TF 纯标定（仍依赖 `hybrid_io` dump）
- 把 VoxelPool kernel 局部加速外推为整链或板端收益

---

## 2. 运行错误台账（已修复，可删中间失败目录）

| 阶段 | 错误类型 | 现象 | 根因 | 改进 |
|---|---|---|---|---|
| M2 | TRT 插件查找失败 | engine 构建找不到 creator | `REGISTER_TENSORRT_PLUGIN` 落在错误命名空间；TRT11 无旧 `BuilderFlag.FP16` | 空命名空间注册；改强类型网络 |
| M4 | DepthNet 导出失败 | 344/256 通道不匹配 | 错误传入 `stereo_metas=None` | 纠正导出形态；不得解读为「TRT 不支持」 |
| M5 | NCU 权限 | `ERR_NVGPUCTRPERM` | 普通用户无 GPU 性能计数器权限 | 临时 `sudo ncu` 采集；系统设置未改 |
| M5 | ranks 强制阈值不稳定 | raw bitwise 对不齐 | PyTorch `argsort(stable=False)` + `grid_sample` ±1 边界 | 改 tuple 语义差≤10；保留最终 VoxelPool/Occ 强制阈值 |
| M6 v1 | 全 INT8 精度崩 | 固定 8 帧 mIoU drop≈10.76 且无速度收益 | 校准样本过少 + 敏感段被量化 | **保留为失败实验记录**（`accept_20260805_192534/` 等）；重构 PTQ |
| M6 | ORT CPU 诊断偏离 | FP16 Q/DQ 在 CPU EP 明显偏 | 执行器差异，非 TRT  alone | 固定 `onnxruntime-gpu` CUDA EP 做三级诊断 |
| M7 | ROS node CUDA 链接 | `__cudaRegisterLinkedBinary` / 空 `CUDA_ARCHITECTURES` | 静态库设备符号未 device-link | `CUDA_RESOLVE_DEVICE_SYMBOLS` + 显式 sm；CUDA 12.4 nvcc |
| M7 | 假成功 exit=0 | accept 失败仍 0 | trap/管道状态处理不当 | 修 `pipefail` / 显式失败退出 |
| M7 | 弹窗/残留进程 | 上次 occupancy_node 未杀 | accept 结束未可靠清理 | PID/setsid 杀进程，避免误杀 agent shell |
| M7 soak | 采样/杀进程误伤 | `pkill -f` 匹配过宽；空 grep 触发 pipefail | 脚本脆弱 | 直连二进制路径；按 PID 采样与清理 |

---

## 3. 指标未达标 / 未达理想（**证据保留，不删**）

### 3.1 M6：显存门槛未单独达标（整体仍 PASS）

| 指标 | 门槛 | 实测 | 结论 |
|---|---:|---:|---|
| FP16→INT8 mIoU drop | ≤1.0 | **0.0704** | PASS |
| L0 p50 时延收益 | ≥3% | **6.24%** | PASS |
| engine device memory 收益 | ≥10% | **4.94%** | **单独未达标** |

**原因分析**：分段 INT8 只量化 main encoder / stereo ref / DepthNet；preprocess、BEV/Occ、VoxelPool、CUDA geometry 仍 FP16，显存大头不在被量化段，故 device memory 改善有限。计划约定「时延 **或** 显存」二选一，故 `performance_pass=true`。  
**证据**：`M6_INT8_FINAL.json`、`M6_SUMMARY.md`；**勿删**。

### 3.2 M6：preprocess / BEV encoder INT8 精度 FAIL（节点回退）

| Profile（dev256） | mIoU | 相对 FP16 drop | 结论 |
|---|---:|---:|---|
| + preprocess INT8 | 17.24 | 18.76 | **精度 FAIL** → 固定 FP16 |
| + BEV encoder INT8 | 21.70 | 14.29 | **精度 FAIL** → 固定 FP16 |
| `main_ref_depthnet` | 36.10 | -0.11（略升） | **最终选用** |

**原因分析**：前处理与 BEV/Occ head 对激活动态范围更敏感；INT8 破坏几何/分类边界。  
**保留**：`export/engines_rework/int8_minmax_n64_{preprocess,bev_encoder}_rollback/`、`main_ref_preprocess` / `main_ref_bev_encoder` 软链、`dev256/pareto_rework.json`、早期 `accept_20260805_192534|193244`。

### 3.3 M6：相对 M3 FP32 的绝对 mIoU 差（非量化闸失败）

| 链 | mIoU | vs M3 37.28 |
|---|---:|---:|
| M3 PyTorch FP32 | 37.28 | 0 |
| C++ 紧凑 JPEG FP16 | 36.5405 | **-0.74** |
| C++ INT8 `main_ref_depthnet` | 36.4701 | **-0.81** |

**原因分析**：差值主要来自 **JPEG/紧凑 preprocess 链** 与 PyTorch 训练流程差异，**不应归因于量化**。生产对比只采用同链 FP16→INT8 drop。  
**证据**：`M6_INT8_FINAL.json` 中 `fp16_absolute_delta_from_m3` / `int8_absolute_delta_from_m3`。

### 3.4 M1→M3：合成几何「segment 快 3×」不成立于真实几何

真实几何下 atomic≈segment（~0.06ms）；NCU 上 segment 相对 atomic 仅约 17–20% kernel duration 缩短。  
**原因**：真实 `(P,I)` 分布与合成不同（I 极多且短）。  
**保留**：`evidence/M3/B6_REAL_GEOMETRY.md`、`evidence/M5/NCU_BEVPOOL.md`。

### 3.5 M7 诚实缺口（功能未做完，非跑挂）

- 标定仍来自 `hybrid_io` dump，**非** CameraInfo/TF
- 30min 内存曲线通过；60min+ 更长时间稳定性未做  
→ 属范围边界，不是失败证据可删项。

---

## 4. 本次清理（约释放 **14.3 GiB**）

删除清单文件已移除（2026-08-28 二次清理）；当时释放约 14.3 GiB，类别见下表。

| 类别 | 示例 | 处理 |
|---|---|---|
| 明确垃圾 | `__pycache__`、孤儿 `evidence/M2_*.json`、空 predictions 目录、旧 colcon log、`BEVDet/build` | **已删** |
| 可再生成中间产物 | 旧 `m6_calib/train`、旧 `m6_quant`、旧 INT8 实验 engines、N=8/16/32 消融 engine/onnx、`full6019/predictions/*.bin` | **已删**；数字留在 JSON/SUMMARY |
| 指标未达标 / 失败分析 | early accept、pareto、FAIL rollback engines、dev256、calibration_ablation*.json | **保留** |
| 生产复现必需 | `hybrid_io/`、`train_stratified64/`、`engines_rework/{fp16,int8_minmax_n64,depthnet_rollback,main_ref_depthnet}`、根目录 M4/M5 FP32 engines、`tests/golden/`、`data/` | **保留** |

清理后粗规模：`export/` ≈30G，`evidence/` ≈0.9G（原 evidence≈8.1G）。

---

## 5. 下一步（2026-08-06 当日；后续已部分完成）

1. **M8**：当日未开始 → 后已完成（公开仓 https://github.com/WaldenPursuer/OccuDeploy）。  
2. 可选：CameraInfo/TF 标定契约（仍未覆盖）。  
3. Jetson：当日待硬件 → **2026-08-28 精度闭环**（BEV/Occ 回退 FP32，val_dev256 mIoU 36.0；L0 为表征，非 300 ms 档）。
