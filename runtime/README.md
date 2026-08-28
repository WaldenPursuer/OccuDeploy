# OccuDeploy C++ Runtime

JPEG/标定到 Occupancy logits 的执行链：

```text
libjpeg → CUDA resize/crop/normalize
→ TRT stereo_ref / 双输出 image encoder
→ CUDA cost volume + camera geometry + CUB ranks
→ TRT DepthNet → 动态 (P,I) VoxelPool IPluginV3
→ TRT pre_process（双帧 channel offset）
→ TRT BEV encoder + occupancy head
```

`EngineRunner` 支持 optimization profile、`setInputShape`、capacity buffer 与外部 device pointer；`OccPipeline::infer()` 热路径不分配显存。时序状态机为 `extra_ref → adj0 → key`。

延迟由同一全链计时器分层：L0 为 device 预处理 tensor→logits；L1 含 host RGB 与 CUDA 预处理；L2 含 JPEG 解码。

## 构建

```bash
cmake --preset x86-release \
  -DTENSORRT_INCLUDE_DIR=$PWD/third_party/TensorRT-OSS/include \
  -DTENSORRT_LIB_DIR=$PWD/third_party/trt_libs
cmake --build --preset x86-release -j
```

无 TensorRT 时根 `CMakeLists.txt` 不编译 `runtime/`。`*.engine` 须在目标机重建。

## API

- `occudeploy::EngineRunner`：动态 shape、buffer 池、enqueue
- `occudeploy::GeometryRanks`：预分配 CUB compact/sort/RLE/scan
- `launch_cost_volume` / `launch_image_preprocess`
- `occudeploy::OccPipeline`：三帧 GPU 链
- `BoundedQueue`：有界队列与断流
