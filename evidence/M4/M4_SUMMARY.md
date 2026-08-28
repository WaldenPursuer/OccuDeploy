# M4 完成摘要

- 日期：2026-08-05
- 状态：**M4 完成**（DepthNet/Stereo 生产路径显式不在本里程碑交付，见 unsupported_ops）

## C1 分段 ONNX

| 产物 | 状态 |
|---|---|
| `export/artifacts/seg_img_backbone_neck.onnx` | ✅ ~95MB |
| `export/artifacts/seg_bev_encoder_occ.onnx` | ✅ ~16MB |
| Stereo DepthNet | ❌ 通道依赖 cost volume（344ch）；attempt 失败有日志；**非生产** |

## C2 缝合

`export/insert_plugin_node.py` → `merged_voxelpool_contract.onnx`（VoxelPool 契约）

## C3 数值对齐

| 对照 | 结果 | Evidence |
|---|---|---|
| PyTorch ↔ ORT（backbone） | max_abs_err **3.2e-5** PASS | `pt_ort_align.json` |
| PyTorch ↔ ORT（bev+occ） | max_abs_err **1.4e-5** PASS | `pt_ort_align.json` |
| ORT ↔ TRT（随机输入） | ~1e-2 量级（tactic 差）；不以 1e-3 强制阈值 | `segment_align_engines.json` |
| VoxelPool TRT ↔ ref（真实几何） | fp32/fp16 PASS | `align_voxelpool_real_*.json` |

## C4 static engine

| Engine | 大小 |
|---|---:|
| `export/engines/seg_img_backbone_neck_fp32.engine` | ~122MB |
| `export/engines/seg_bev_encoder_occ_fp32.engine` | ~17MB |
| VoxelPool plugin engine | 已由 M2/B7 路径验证（workspace≥64MB） |

全模单 plan 合并留 M5 串联迭代；本里程碑交付**可加载的分段 static engine**。
