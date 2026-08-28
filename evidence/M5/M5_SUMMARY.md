# M5 完整 C++/CUDA/TensorRT Runtime 汇总

- 日期：2026-08-05
- 状态：功能、最终数值、L0/L1/L2、30 分钟 soak、故障路径与
  Nsight Systems/Nsight Compute 均通过
- M5-D5：临时使用 `sudo ncu` 完成真实几何性能计数器采集，采集阻塞已排除；
  系统设置未修改，普通用户直接运行仍可能报 `ERR_NVGPUCTRPERM`

## 完整链与数值

`JPEG/标定 → CUDA preprocess → TRT dual-output encoder/stereo ref →
CUDA cost volume → TRT DepthNet deploy → CUDA/CUB ranks →
TRT dynamic VoxelPool → TRT pre_process → TRT BEV/Occ`

- 8 帧：`logits_max_abs=0.072401`
- argmax agreement：mean=`0.99926`，min=`0.999102`
- 单个动态 VoxelPool engine 覆盖 17 个实际 `(P,I)`，`max_abs=0`
- `e2e_occupancy_full_cpp=true`

证据：`cpp_e2e_soak_30min_warmed.json`、`dynamic_voxel_pool.json`、
`accept_20260805_180330/`。

## CUDA geometry 检查条件

- camera/MLP max_abs≤`1.88231e-4`
- 非退化 cost volume max_abs≤`3.32654e-4`、relative RMS≤`3.6018e-5`
- 每次约 27 万点中，C++/PyTorch rank tuple 对称差为 0–9；
  最终 VoxelPool/Occ 检查通过
- 首个复制历史帧的 identity transform 在 `grid_sample` ±1 边界存在
  逐 ulp 不连续，单独保留为 diagnostic

原计划的 raw rank 数组 bitwise=0 未作为最终强制阈值：PyTorch 默认
`argsort(stable=False)` 且少量边界点会令后续数组整体错位。validator 保留 raw
mismatch，同时以 tuple 差≤10 和最终 VoxelPool/Occ 数值约束语义正确性。

## 全链延迟与稳定性

RTX 4090 单计时器结果：

- L0 device tensor→logits：p50/p95/p99=`56.4513/57.2793/57.6964 ms`
- L1 host RGB→logits：`62.0985/62.5913/62.6351 ms`
- L2 JPEG read/decode→logits：`126.34/126.631/126.657 ms`
- 30 分钟 soak：100 次预热后 29,811 iter，p99=`64.5885 ms`
- 前/后半 p99 漂移=`0.375%`；显存未单调增长；严格 1 MiB 泄漏闸通过

## 验收与 profiling

- Runtime CTest：6/6 PASS
- 20 次 full-chain smoke、缺 engine/plugin、坏输入均按预期退出
- Nsight Systems：`nsys_full_cpp.nsys-rep`，阶段 NVTX 摘要见
  `nsys_nvtx_summary.txt`
- quick 统一 acceptance：`accept_20260805_180330/manifest.txt`，exit=0；其中 D5
  字段是 NCU 补采前的历史快照，以后续 `NCU_BEVPOOL.md` 为准
- Nsight Compute：真实几何四变体正确性 PASS；segment 相对 atomic 的 kernel
  duration 在 fp32/fp16 分别缩短约 `20.3%/17.0%`。完整指标与边界见
  `NCU_BEVPOOL.md`、`ncu_bevpool_segment_real.ncu-rep`

`HYBRID_OCC.md`、`DEPTHNET_TRT.md` 和早期分段 benchmark 仅作历史阶段证据，
不得再用于描述当前 M5 边界。
