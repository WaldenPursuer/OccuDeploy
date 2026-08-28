# Upstream: camera-only occupancy 配置

官方 BEVDet Occupancy 测试流水线包含 `LoadPointsFromFile`。Occupancy 评分不依赖 LiDAR 点云文件；camera-only 配置从 `test_pipeline` 中去掉该加载器，GT 仍由 `NuScenesDatasetOccpancy.evaluate()` 计算。

本仓库副本：`configs/bevdet-occ-r50-4d-stereo-24e_384704_camonly.py`（放入 BEVDet `configs/bevdet_occ/` 时需修正 `_base_` 相对路径）。

DepthNet 导出须保留立体代价体通道，见 [`operators.md`](operators.md)。
