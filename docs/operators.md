# 导出边界与算子分工

图像 backbone / FPN、BEV encoder、Occupancy head 导出为 ONNX 并构建 TensorRT engine。下列部分不进入静态 ONNX 全图。

| 模块 | 放置 | 原因 |
|---|---|---|
| BEVPoolV2 | `IPluginV3` + CUDA | 动态 `(P,I)` 稀疏聚合 |
| ranks / interval | C++ CUB | 依赖每帧几何，非固定图 |
| 立体 cost volume | CUDA `grid_sample` | 位姿相关的 `gen_grid` |
| 4D `shift_feature` | Runtime 帧管理 | 时序位姿 |

DepthNet CNN 在 `use_dcn=False` 时为标准 Conv/BN/ReLU/SE/ASPP，可走 TRT。导出时必须带立体代价体通道；`stereo_metas=None` 会得到错误的输入通道数（缺少代价体维）。
