# OccuDeploy C++ Runtime（M5 完整链）

TensorRT 11 C++ Runtime 已实现 JPEG/标定到 Occupancy logits 的完整执行链：

```text
libjpeg → CUDA resize/crop/normalize
→ TRT stereo_ref / dual-output image encoder
→ CUDA cost volume + camera geometry + CUB ranks
→ TRT DepthNet deploy → dynamic-P/I VoxelPool IPluginV3
→ TRT pre_process（直接写入双帧 channel offset）
→ TRT BEV encoder + occupancy head
```

`EngineRunner` 支持 optimization profile、`setInputShape`、capacity buffer pool
和外部 device pointer；`OccPipeline::infer()` 循环中不分配显存。完整链使用严格
`extra_ref → adj0 → key` 状态机。

延迟定义由同一个全链计时器产生：

- L0：device 预处理 tensor → logits。
- L1：host RGB → H2D + CUDA 预处理 → logits。
- L2：JPEG 文件读取/libjpeg 解码 → L1 → logits。

## 构建

与 plugin 相同，需提供 TensorRT 头文件与库目录：

```bash
cmake --preset x86-release \
  -DTENSORRT_INCLUDE_DIR=$PWD/third_party/TensorRT-OSS/include \
  -DTENSORRT_LIB_DIR=$PWD/third_party/trt_libs
cmake --build --preset x86-release -j
```

`third_party/trt_libs` 需含 `libnvinfer.so` 与 `libnvinfer.so.11`（可软链到 conda
`tensorrt_libs`）。可执行文件通过 `BUILD_RPATH` 定位该目录。

无 TensorRT 时根 `CMakeLists.txt` 不会 `add_subdirectory(runtime)`。

## 运行

导出 golden、构建完整 engine：

```bash
conda run -n bevdet python scripts/m5_hybrid_occ_pipeline.py --num 9
conda run -n occudeploy python scripts/build_m5_full_engines.py
conda run -n occudeploy python scripts/build_dynamic_voxel_pool.py
```

`*.engine`/`*.plan` 被 gitignore，必须在目标机器本地重建；TensorRT plan 不应跨
GPU/TensorRT/plugin 版本复制。若只需审核已有本地工件，可运行
`bash benchmarks/scripts/accept_m4.sh --quick` 做 checker/反序列化 smoke。

完整 C++ 数值和单计时器基准（跳过 scene 边界的重复帧 0，验收帧 1–8）：

```bash
./build/x86-release/runtime/occu_infer_e2e \
  --dump-dir export/hybrid_io --engines-dir export/engines \
  --plugin build/x86-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so \
  --start-frame 1 --frames 8 --iterations 20 --input-iterations 3 \
  --json evidence/M5/cpp_e2e.json

bash benchmarks/scripts/accept_m5.sh --quick
```

`occu_bench_runtime` 仍保留为单段诊断工具，不能替代上述全链计时。

## API 概要

- `occudeploy::EngineRunner`：动态 shape/profile、容量 buffer、外部地址、enqueue。
- `occudeploy::GeometryRanks`：预分配 CUB compact/sort/RLE/scan。
- `launch_cost_volume` / `launch_image_preprocess`：CUDA 几何与图像输入。
- `occudeploy::OccPipeline`：完整三帧 GPU 链。
- `BoundedQueue`：bounded queue、timeout、stop/reset 断流控制原语。
