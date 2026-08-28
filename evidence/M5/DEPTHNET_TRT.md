# M5 Stereo DepthNet CNN → TensorRT

- 日期：2026-08-05
- Engine：`export/engines/seg_depthnet_stereo_cnn_fp32.engine`
- ONNX：`export/artifacts/seg_depthnet_stereo_cnn_fp32.onnx`
- TensorRT：11.2.1.2，RTX 4090

## 修正后的边界

M4 的失败不是 TensorRT 不支持 DepthNet，而是导出时传入
`stereo_metas=None`，使训练权重所需的 `256 + 88 = 344` 通道退化成
256 通道。

本次正确拆分：

```text
host: pose + gen_grid + grid_sample → raw cost_volume (6,88,96,176)
TRT:  reduce/SE + cost_volumn_net + 344ch concat + ASPP/depth_conv/context
      → depth_context (6,120,24,44)
```

配置 `use_dcn=False`，因此 CNN 图中没有 DCN 插件依赖。

## 真实 val 对齐（8 帧 / 16 次 DepthNet）

| 检查条件 | 结果 |
|---|---|
| 拆分 wrapper vs 原始 PyTorch | max_abs = 0 |
| PT vs TRT max_abs | mean 2.01e-2；max 2.38e-2；阈值 5e-2 |
| PT vs TRT relative RMS | mean 2.28e-4；max 2.39e-4；阈值 5e-4 |
| Hybrid occ argmax 一致率 | mean 0.99886；min 0.99862 |
| 总检查条件 | `all_depthnet_pass=true`、`all_pool_pass=true`、`all_occ_pass=true` |

DepthNet 输出绝对值最大约 50.7，因此 relative RMS 是主要尺度无关检查条件。
证据：`hybrid_occ_pipeline.json`、`depthnet_phase_a.log`、
`depthnet_phase_b.log`。

## 延迟

真实 val 激活 C++ Runtime（200 iter）：

- L0 p50/p95/p99：1.590 / 1.660 / 1.666 ms
- L1 p50/p95/p99：4.044 / 4.202 / 4.329 ms

证据：`runtime_bench_depthnet_real.json`。

## 仍未 TRT/C++ 化

1. 位姿相关 `gen_grid/grid_sample` cost volume。
2. ranks 生成。
3. 多帧状态与调度。

因此 `e2e_occupancy_full_cpp=false`。
