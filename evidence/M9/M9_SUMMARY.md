# M9 — Jetson Orin NX 16GB Super

配置与桌面 M3–M6 相同：BEVDet Occupancy R50 4D-Stereo **384×704**。Engine 在目标机重建（TensorRT 10.7，sm_87），不复用 RTX 4090 plan。

| 项 | 结果 |
|---|---|
| 任务精度 val_dev256 | 板上 mIoU **36.03**（BEV=FP32 的 FP16 配置）/ **35.98**（`main_ref_depthnet`） |
| BEV/Occ | TensorRT 10.7 上 FP16 数值溢出；该段回退 **FP32** 后精度闭环 |
| 25W L0 p50 | 1752 ms |
| MAXN_SUPER L0 p50 | 1560 ms |
| 桌面对照 L0 | 4090 同链 FP16 28.74 ms / INT8 26.95 ms |
| 峰值统一内存 | 约 8.6–9.2 GiB |

端到端延迟由 3D BEV（约 600 ms）与 4D 立体几何循环（约 790 ms）主导。图像侧选择性 INT8 已生效。该延迟为保真配置在 Orin NX 16GB 上的表征，不是 300 ms 实时产品档。

2026-08-27 溢出链路上的 mIoU≈4.3 与 L0≈1178.9 ms 已作废。主机 scaffold 在 `scaffold_20260806_164024/`。板端脚本：`scripts/m9_*.sh`、`cmake --preset jetson-release`。
