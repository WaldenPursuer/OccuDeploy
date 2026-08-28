# M4 unsupported / deferred ops

## 已交付

| 段 | 产物 |
|---|---|
| Image backbone+neck | ONNX + TRT FP32 engine |
| BEV encoder + Occ head | ONNX + TRT FP32 engine |
| VoxelPool | IPluginV3 + 契约 ONNX；真实几何对齐 PASS |

## M4 导出尝试的准确结论

| 模块 | 实测结论 | 后续 |
|---|---|---|
| Stereo DepthNet | M4 用 `stereo_metas=None` 做了错误的 mono 形态尝试：训练权重需要 `256 + 88 = 344` 通道，实际只给 256 通道；这不是 TRT 不支持 DepthNet 的结论 | M5 拆为 host cost volume + TRT DepthNet CNN，并用真实 val 激活做 PT↔ORT↔TRT 对齐 |
| ranks 生成 | 非 ONNX | host `voxel_pooling_prepare_v2` 或 C++ 移植 |
| 4D `shift_feature` | 位姿依赖 | Runtime 帧管理 |

本配置 `depthnet_cfg.use_dcn=False`，DepthNet CNN 主体是标准 Conv/BN/ReLU/SE/ASPP。
当前真正保留在 host 的难点是位姿相关的 `gen_grid` / `grid_sample` cost volume，
不是 344 通道之后的 CNN 本身。

## 数值对照门槛

- **强制阈值**：PyTorch ↔ ORT 分段（tol 1e-4）— **已通过**
- **参考阈值**：ORT ↔ TRT 随机输入可到 ~1e-2（不同 tactic）；应用真实中间激活再收紧
- VoxelPool：真实几何 TRT 对齐 — **已通过**
