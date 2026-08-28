# OccuDeploy C++ 运行时

从 JPEG 和解码后的标定，到占用网络输出，执行顺序如下：

```text
JPEG 解码 → CUDA 缩放、裁剪、归一化
→ TensorRT 立体参考支路 / 双输出图像编码器
→ CUDA 立体代价体、相机几何、CUB 排序
→ TensorRT 深度网络 → 动态尺寸的体素池化插件
→ TensorRT 预处理（两帧特征写到通道偏移）
→ TensorRT 鸟瞰编码器与占用头
```

`EngineRunner` 负责优化配置、输入形状、缓存池和外部设备指针。流水线在推理过程中不再申请显存。三帧状态顺序为：额外参考帧、相邻帧、当前关键帧。

延时用同一只计时器分层：从设备侧预处理张量到网络输出；再加上主机图像拷贝与 CUDA 预处理；再加上 JPEG 文件读取和解码。

## 构建

```bash
cmake --preset x86-release \
  -DTENSORRT_INCLUDE_DIR=$PWD/third_party/TensorRT-OSS/include \
  -DTENSORRT_LIB_DIR=$PWD/third_party/trt_libs
cmake --build --preset x86-release -j
```

找不到 TensorRT 时，根目录的 CMake 不会编译运行时。引擎文件必须在目标机器上重新生成。

## 接口

- `EngineRunner`：动态形状、缓存池、入队执行
- `GeometryRanks`：预先分配的 CUB 压缩、排序、游程和扫描
- 立体代价体与图像预处理的 CUDA 入口
- `OccPipeline`：三帧 GPU 流水线
- `BoundedQueue`：有界队列与断流
