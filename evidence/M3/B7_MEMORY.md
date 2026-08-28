# B7 显存 / workspace 粗测

| 指标定义 | 数值 |
|---|---|
| PyTorch max_memory_allocated (bs=1) | **1.936 GB** |
| PyTorch max_memory_reserved (bs=1) | 2.348 GB |
| nvidia-smi 全量 val (bs=2) | ~8.7 GB |
| TRT VoxelPool min workspace | {'fp16_False': 64, 'fp16_True': 64} |

**采购建议（2026-08-05 当日）**：Orin Nano Super 8GB（推荐默认）；下单前用板端 TRT FP16 全模 engine 复核。

**后续覆盖（2026-08-06 / 08-28）**：采购改为 Orin NX **16GB** Super；保真链路上板端峰值统一内存约 **8.6–9.2 GiB**（[`evidence/M9/M9_SUMMARY.md`](../M9/M9_SUMMARY.md)），8GB 余量不足的判断成立。

理由：PyTorch allocator peak 1.936GB；全量 val nvidia-smi≈8.7GB（含非模型开销）。VoxelPool 插件在真实几何上 TRT 构建成功且数值对齐。完整 384×704 TRT FP16/INT8 预计可进 8GB，但须板端实测确认。

原始 JSON：`evidence/M3/b7_memory.json`
