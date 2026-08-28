# M5-D5 Nsight Compute：真实几何 BEVPool

- 日期：2026-08-05
- GPU：NVIDIA GeForce RTX 4090（SM 8.9）
- Nsight Compute：2024.1.1
- 用例：`tests/golden/real_val_median`，`P=271918`、`I=163771`、
  `C=32`、`out_voxels=640000`
- 状态：临时使用 `sudo ncu` 成功采集；M5-D5 采集阻塞已排除
- 系统权限：未修改；普通用户直接运行 `ncu` 仍可能出现
  `ERR_NVGPUCTRPERM`

## 正确性

- atomic fp32：max_abs=`4.768e-07`，PASS
- segment fp32：max_abs=`4.768e-07`，PASS
- atomic fp16：max_abs=`1.470e-03`，PASS
- segment fp16：max_abs=`1.470e-03`，PASS

## Kernel 指标

| 变体 | Duration | Memory Throughput | SM Throughput | Achieved Occupancy | DRAM Throughput |
|---|---:|---:|---:|---:|---:|
| atomic fp32 | 67.26 us | 640.59 GB/s | 25.11% | 78.35% | 65.20% |
| segment fp32 | 53.63 us | 407.99 GB/s | 33.09% | 86.62% | 41.53% |
| atomic fp16 | 65.18 us | 629.42 GB/s | 26.62% | 74.77% | 64.09% |
| segment fp16 | 54.08 us | 479.10 GB/s | 33.96% | 83.45% | 48.77% |

真实几何下 segment 相对 atomic 的 kernel duration：

- fp32：`1.254x`，约缩短 `20.3%`
- fp16：`1.205x`，约缩短 `17.0%`

atomic 的 DRAM/Memory throughput 更高但 duration 更长，表现为更明显的
memory-bound；segment 的 SM throughput 与 achieved occupancy 更高。该结论仅用于
BEVPool kernel 选型，不能外推为整条 Occupancy 流程同等加速；全链瓶颈仍以
`nsys_full_cpp.nsys-rep` 为准。

## 原始证据

- `ncu_bevpool_segment_real.ncu-rep`
- `ncu_bevpool_segment_real.log`
- `ncu_bevpool_segment_real.csv`
- `ncu_bevpool_segment_real_raw.csv`
- `ncu_bevpool_segment_real_session.csv`

采集命令记录在 session CSV 中；本次未修改系统 profiling 权限设置。
