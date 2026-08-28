# M5 Hybrid Occ 近似链（历史阶段证据）

- 日期：2026-08-05
- 脚本：`scripts/m5_hybrid_occ_pipeline.py`（bevdet）+ `scripts/m5_hybrid_trt_eval.py`（occudeploy）
- 证据：`hybrid_phase_a.json` / `hybrid_occ_pipeline.json` / `runtime_bench_voxelpool_real.json`

> 本文保留 15:01 的 hybrid 中间阶段，不再代表 M5 最终边界。完整 C++/CUDA/TRT
> 链见 `M5_SUMMARY.md` 与 `cpp_e2e.json`；禁止继续引用本文的
> `e2e_occupancy_full_cpp: false` 描述当前实现。

## 链定义（表述边界）

```text
images
  → [torch host] backbone + stereo cost volume (pose/grid_sample) + ranks
  → [TRT] Stereo DepthNet CNN（显式输入 raw 88ch cost volume）
  → [TRT] VoxelPool IPluginV3
  → [TRT] pre_process + 2-frame channel pack
  → [TRT] seg_bev_encoder_occ_fp32.engine
  → occ logits
```

- `e2e_occupancy_approx: true`
- `e2e_occupancy_full_cpp: false`（cost volume / ranks / 帧管理仍 host）
- **禁止**把 hybrid_core 或分段 L0 相加冒充全链 Occ E2E

## 数值对齐（8 帧 val）

| 项 | 结果 |
|---|---|
| DepthNet CNN PT vs TRT | **PASS**；mean/max max_abs = 2.01e-2 / 2.38e-2；mean relative RMS = 2.28e-4 |
| DepthNet CNN PT vs ORT | **PASS**；真实激活，阈值 max_abs≤5e-2 且 relative RMS≤5e-4 |
| TRT DepthNet→VoxelPool vs torch pool | **PASS**；8 帧、15 个静态 (P,I) profile，max_abs≤2.76e-3 |
| 完整 Hybrid occ logits | mean max_abs≈**5.29e-2**；argmax mean/min = **0.99886 / 0.99862** |
| 语义检查条件 | **all_depthnet_pass ∧ all_pool_pass ∧ all_occ_pass = true** |

说明：DepthNet 输出绝对值最大约 50.7，因此同时用 relative RMS 检查条件，避免只看
约 2e-2 的绝对误差误判。原始 VoxelPool 相同输入插件对齐仍为 max_abs=0。

## 延迟（本机 4090）

| 量 | 值 | 含义 |
|---|---:|---|
| torch 全模 e2e（含 DepthNet） | ~331 ms | Phase A，含数据与 host DepthNet |
| hybrid_core（DepthNet×2 + pool×2 + preprocess×2 + bev） | ~40.9 ms | **不含** backbone/cost volume/ranks；Python 包装测量 |
| TRT DepthNet CNN（Python） | ~5.64 ms/帧 | 含 Python context 创建开销 |
| C++ DepthNet CNN L0 p50 | **1.590 ms** | 真实 val 激活；`runtime_bench_depthnet_real.json` |
| TRT bev（Python） | ~19.7 ms | 含 Python context 创建开销 |
| C++ VoxelPool L0 p50（真实几何） | **0.123 ms** | `runtime_bench_voxelpool_real.json` |
| C++ VoxelPool L1 p50 | 5.46 ms | 含 H2D/D2H |
| C++ bev L0 p50 | 11.23 ms | 与 D2 分段一致量级 |

## 产物

- Engine：`seg_depthnet_stereo_cnn_fp32.engine`、`seg_pre_process_fp32.engine`、
  `voxel_pool_hybrid_fp32.engine`、`seg_bev_encoder_occ_fp32.engine`
- Dump：`export/hybrid_io/frame_*` + `trt_inputs_frame0_key/`
- C++：`OccPipeline` 可加载 DepthNet CNN / VoxelPool / pre_process / bev

## 复现

```bash
# Phase A
conda activate bevdet
cd third_party/BEVDet
python ../../scripts/m5_hybrid_occ_pipeline.py --num 8

# Phase B
conda activate occudeploy
cd ../..
python scripts/m5_hybrid_trt_eval.py

# C++ 分段（真实几何 VoxelPool）
./build/x86-release/runtime/occu_bench_runtime \
  --engines-dir export/engines \
  --plugin build/x86-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so \
  --input-dir export/hybrid_io/trt_inputs_frame0_key \
  --no-backbone --warmup 50 --iters 200 \
  --json evidence/M5/runtime_bench_voxelpool_real.json
```

## 已知限制

1. Stereo cost-volume 的位姿变换与 `grid_sample` 仍在 host；**DepthNet CNN 已进 TRT**。
2. ranks 生成和两帧调度仍在 host，故不能称全 C++ E2E。
3. VoxelPool engine 为**静态 (P,I)**；帧间 P/I 变化需重建或动态 shape（未做）。
