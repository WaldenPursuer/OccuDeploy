# M5 D3 / D4 稳定性与 Nsight

## D3：DepthNet CNN TRT 30 分钟 soak

- 实际 wall time：**1861.049 s（31 分 01 秒）**
- iterations：320,000；warmup：100
- 退出码：**0**
- L0 p50/p95/p99：1.588 / 1.601 / 1.634 ms
- L1 p50/p95/p99：4.043 / 4.293 / 4.584 ms
- 显存：采样约 4.6–4.8 GiB，无单调增长
- 温度：主要约 54–70 °C

证据：

- `soak_depthnet_30min.json`
- `soak_depthnet_30min.log`
- `soak_gpu_telemetry.csv`

边界：这是新接入的 DepthNet CNN 分段 soak，不是全 C++ Occupancy E2E；
cost volume/ranks 仍在 host。

## D4：Nsight Systems Hybrid timeline

命令对 1 个真实 val frame 采集 NVTX + CUDA：

```text
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  python scripts/m5_hybrid_trt_eval.py \
  --max-frames 1 --ort-frames 0 --reuse-engines
```

NVTX 汇总（多次 warmup/计时调用）：

| Range | instances | median |
|---|---:|---:|
| `depthnet_cnn_trt` | 48 | 5.076 ms |
| `voxel_pool_trt` | 48 | 0.222 ms |
| `pre_process_trt` | 48 | 5.041 ms |
| `bev_occ_trt` | 56 | 16.453 ms |

GPU kernel 汇总中 `bevpool_segment_kernel<float>` 为 48 次、均值约 57.1 µs。

产物：

- `nsys_hybrid_depthnet_trt.nsys-rep`
- `nsys_hybrid_depthnet_stats_nvtx_sum.csv`
- `nsys_hybrid_depthnet_stats_cuda_gpu_kern_sum.csv`

## D5：Nsight Compute 状态

真实几何 `real_val_median` 正确性四变体均 PASS。临时使用 `sudo ncu --set full`
完成性能计数器采集，未修改系统 profiling 权限设置：

- segment fp32：53.63 us，相对 atomic 67.26 us 缩短约 20.3%
- segment fp16：54.08 us，相对 atomic 65.18 us 缩短约 17.0%
- segment 的 SM throughput / achieved occupancy 更高；atomic 更偏 memory-bound

证据：`NCU_BEVPOOL.md`、`ncu_bevpool_segment_real.ncu-rep`、
`ncu_bevpool_segment_real.csv`。原 `ERR_NVGPUCTRPERM` 已通过本次临时 root
采集解决。
