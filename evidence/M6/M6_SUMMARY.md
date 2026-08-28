# M6 显式 Q/DQ 分段 INT8 优化

- 日期：2026-08-05
- GPU：NVIDIA GeForce RTX 4090
- TensorRT：11.2.1.2
- 状态：**生产 INT8/FP16 Pareto 点通过**
- 最终选用配置：`main_ref_depthnet`（main encoder、stereo ref 和回退后的
  DepthNet 使用显式 INT8，其余 TRT 段 FP16；VoxelPool/CUDA geometry 保持原精度）

## 校准与图生成

- 64 个 train 样本，来自 64 个不同 scene；确定性 scene-stratified 采样，
  与 val 完全分离。激活以 FP16 落盘，manifest 记录 token、scene、
  config/checkpoint SHA256。
- 固定 N=`8/16/32/64` 嵌套校准消融。main encoder p50 分别为
  `1.3428/1.3440/1.3423/1.3701 ms`，stereo ref 为
  `0.6594/0.6523/0.6564/0.6518 ms`。
- FP16 ONNX 保持外部 FP32 I/O；量化前执行 `quant_pre_process`，只处理
  Conv/Gemm/MatMul，移除旧方案的 `ForceQuantizeNoInputCheck` 与
  `DedicatedQDQPair`。
- 激活/权重使用 signed-symmetric INT8、per-channel weight；
  zero-point 全为 0、scale 有限且为正、I/O 契约不变。
- TensorRT 以 `STRONGLY_TYPED` 构图；Inspector 在最终 profile 中识别到
  85 个 INT8 计算层，证明不是“只有 Q/DQ 节点而未采用 INT8 tactic”。

## 三级数值诊断

独立 8 帧 val 激活上执行 FP32 ONNX → FP16 ONNX → ORT CUDA QDQ → TRT：

- main encoder：FP32→ORT-QDQ relative RMS=`0.1914`、cosine=`0.9816`；
  ORT-QDQ→TRT relative RMS=`0.1995`、cosine=`0.9801`；54/56 个计算层 INT8。
- stereo ref：FP32→ORT-QDQ relative RMS=`0.1459`、cosine=`0.9894`；
  ORT-QDQ→TRT relative RMS=`0.1412`、cosine=`0.9900`；9/11 个计算层 INT8。
- 抽检 Q/DQ 激活饱和率最大值为 `0`；诊断门槛 cosine≥`0.98`、饱和率≤`5%`
  全部通过。
- ORT CPU 对 opset 19 FP16 Q/DQ 的结果明显偏离，因此诊断固定使用同版本
  `onnxruntime-gpu 1.19.2` CUDA EP；这属于执行器差异，不通过放宽 TRT 容差掩盖。

## 256 帧开发集

固定 val-dev256（150 scenes）使用 camera mask，mIoU 排除 free：

| Profile | mIoU | 相对 FP16 drop | L0 p50 | 时延收益 | 结论 |
|---|---:|---:|---:|---:|---|
| FP16 | 35.9980 | 0 | 28.9644 ms | 0 | 基线 |
| main + ref INT8 | 36.0647 | -0.0667 | 27.3208 ms | 5.67% | PASS |
| main + ref + DepthNet rollback INT8 | 36.1049 | -0.1068 | 26.8584 ms | 7.27% | **最终选用** |
| + preprocess rollback INT8 | 17.2394 | 18.7586 | 26.9057 ms | 7.11% | 精度 FAIL |
| + BEV encoder rollback INT8 | 21.7034 | 14.2946 | 26.4602 ms | 8.65% | 精度 FAIL |

preprocess 与 BEV/Occ 对 INT8 仍高度敏感，已固定保留 FP16。最佳 PTQ 的
mIoU drop≤1.0，因此按预定条件不触发与生产候选无关的 QAT；决策记录在
`qat_decision.json`。旧 4 样本头部 QAT 仅作为历史实验保留，不参与生产结论。

## 6019 帧最终结果

紧凑流式 C++ 输入只保存 JPEG 路径、标定和 token；不保存 6019 帧中间激活。
完整 Occ3D val 结果：

| Profile | mIoU | L0 p50/p95/p99 | stream L0 p50/p95/p99 |
|---|---:|---:|---:|
| FP16 | 36.5405 | 28.7442/29.4025/30.0751 ms | 28.0721/29.1682/29.4988 ms |
| main_ref_depthnet | 36.4701 | 26.9503/27.3581/27.4132 ms | 25.9823/27.1212/27.3871 ms |

- 同链 FP16→INT8 mIoU drop=`0.07035`，通过 ≤`1.0` 门槛。
- L0 p50 改善=`6.2409%`，通过 ≥`3%` 门槛。
- engine device memory 合计改善=`4.9351%`，未达到单独的 10% 门槛，但
  本计划是“时延或显存”二选一，故整体性能闸通过。
- M3 PyTorch FP32 mIoU=`37.28`；当前 C++ 紧凑 JPEG preprocess 的 FP16/INT8
  与其绝对差分别为 `-0.7395/-0.8099`。生产量化结论只使用同链
  FP16→INT8 差值，不把预处理链差异归因于量化。

## 证据

- `calibration_ablation.json`、`calibration_ablation_n{8,16,32,64}.json`
- `qdq_diagnostics_n64.json`、`inspector_int8_minmax_n64_*.json`
- `ORT_PROVIDER_NOTE.md`
- `dev256/pareto_rework.json`、`dev256/precision/`、`dev256/runtime/`
- `qat_decision.json`
- `full6019/pareto_rework.json`、`full6019/precision/`、`full6019/runtime/`
- `M6_INT8_FINAL.json`
- `accept_rework_20260805_210726/manifest.txt`（`--quick` exit=0）
- `benchmarks/scripts/accept_m6.sh`

## 最终结论

旧“全 INT8 失败、固定 8 帧、生产推荐 FP16”的结论已被本次重构取代。
M6 现在可以表述为：通过 scene-stratified PTQ、ORT/TRT 三级诊断、节点回退和
256→6019 分阶段强制阈值，获得相对同链 FP16 mIoU 下降 0.0704、L0 p50 提升
6.24% 的可生产分段 INT8 profile。不应写成全模型 INT8，也不得把
kernel/engine 局部收益外推为 Jetson 板端收益。
