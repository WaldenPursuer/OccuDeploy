# OccuDeploy

本项目把多相机三维占用栅格（Occupancy）推理落到可部署形态：计算图按段交给 TensorRT，稀疏聚合用自定义 CUDA 算子，端到端由 C++ 运行时执行，并提供 ROS 2 Humble 节点。

公开仓库：https://github.com/WaldenPursuer/OccuDeploy

仓库只包含源码与构建配置。模型权重、数据集、已序列化的推理引擎以及评测记录均不随仓库分发。推理引擎必须在目标显卡和对应的 TensorRT 版本上重新构建，不能在不同设备之间拷贝。

## 项目配置

| 项目 | 说明 |
|---|---|
| 网络结构 | BEVDet-Occ，骨干为 ResNet-50，带时序立体深度；输入分辨率为 384×704 |
| 输出 | 语义占用体素，空间网格为 200×200×16，共 18 类 |
| 量化策略 | 生产配置名为 `main_ref_depthnet`：图像编码器、立体参考支路和深度网络使用 INT8；体素池化与鸟瞰图/占用头使用浮点 |
| 桌面端精度 | 鸟瞰图与占用头使用半精度（FP16） |
| 板端精度 | 在 TensorRT 10 上，鸟瞰图与占用头使用单精度（FP32），该段不使用半精度 |
| 编译架构 | 同时生成 Orin 的 `sm_87` 与桌面 Ada 的 `sm_89`；Jetson 预设只编 `sm_87` |
| 推理引擎 | 在本机生成，不能跨显卡或跨 TensorRT 版本复用 |
| 中间件 | ROS 2 Humble 节点发布占用栅格和点云 |

Python 需要两套 Conda 环境，不要混用：

- `bevdet`：跑上游 PyTorch 参考网络（Python 3.8、PyTorch 1.10、CUDA 11.3、MMCV 1.5.3）
- `occudeploy`：编译插件、导出 ONNX、构建 TensorRT 以及运行 C++ 程序（Python 3.10、CUDA 12.4 版 PyTorch、TensorRT 11 的 pip 包）

桌面编译：

```bash
cmake --preset x86-release && cmake --build --preset x86-release
```

Jetson 上编译：

```bash
cmake --preset jetson-release && cmake --build --preset jetson-release
```

C++ 链接 TensorRT 时，把头文件目录指到 TensorRT 开源仓库的 `include`（桌面使用 `release/11.1` 分支），库目录指到 pip 安装路径或 JetPack 系统库。第三方源码用下面命令按固定版本拉取：

```bash
bash scripts/fetch_third_party.sh
```

其中 BEVDet 固定在提交 `f71858d`。

## 推理框架

整图按「动态几何」和「自定义归约」切开，拆成多段 TensorRT 引擎，由 `OccPipeline` 在同一条 CUDA 流上依次执行。时序上使用三帧，状态顺序为：额外参考帧 → 相邻帧 → 当前关键帧。

```text
JPEG 或已解码的 RGB
        │
        ▼
CUDA 缩放、裁剪、归一化（半精度，NCHW）
        │
        ▼
TensorRT 立体参考支路
TensorRT 双输出图像编码器（当前帧与参考帧）
        │
        ▼
CUDA 立体代价体、相机几何、CUB 排序与分段
        │
        ▼
TensorRT 深度网络 → 动态尺寸的体素池化插件（两遍）
        │
        ▼
TensorRT 预处理（把两帧特征拼到通道维）
        │
        ▼
TensorRT 三维鸟瞰编码器与占用头
        │
        ▼
按通道取最大值，得到 200×200×16 的无符号八位栅格
```

`EngineRunner` 负责优化配置、动态张量形状和设备侧缓存池。推理热路径上不再申请显存。延时按同一只计时器分层：设备侧张量到网络输出为第一层；含主机到设备拷贝和 CUDA 预处理为第二层；再含 JPEG 解码为第三层。

ROS 2 节点在工作线程里调用同一套流水线，主执行器只负责组帧和发布。输入可以是内部二进制转储，也可以是压缩图像话题。标定和位姿在主机几何模块中使用，不进入 ONNX。

## 算子设计

**鸟瞰池化（BEVPoolV2）**  
TensorRT 插件，七个输入：特征、深度、排序索引和区间。CUDA 侧提供原子加与区间分段两种实现，累加在单精度中完成。点数与区间数为动态维，由主机在每帧算完排序索引后写入。

**立体深度网络**  
与位姿相关的网格生成和网格采样留在 CUDA 主机侧，不放进静态 ONNX。深度网络主体是普通卷积、批归一化、ReLU、通道注意力和空洞金字塔，可以交给 TensorRT。输入通道数必须等于图像特征通道加上代价体通道；若导出时关掉立体元数据，通道数会少一截，图是错的。

**几何与排序**  
视锥投影、区间压缩、排序和前缀和使用预先分配的 CUB 临时空间，结果交给体素池化。

**分段整型量化**  
只对激活分布适合逐张量量化的图像子图插入量化/反量化节点。鸟瞰预处理和占用三维卷积保持浮点，避免长尾激活把量化尺度拉偏、大量数值被量化成零。

**板端鸟瞰段**  
在 Orin 的 TensorRT 10.7 上，占用段若用半精度会出现非有限值，因此该段改为真正的单精度引擎；图像侧整型量化仍按 `main_ref_depthnet` 构建。

## 目录

| 路径 | 作用 |
|---|---|
| `plugins/voxel_pool_v3/` | 鸟瞰池化的 CUDA 与 TensorRT 插件 |
| `runtime/` | C++ 流水线、几何、代价体、图像预处理 |
| `export/insert_plugin_node.py` | 在契约 ONNX 中插入插件节点 |
| `quantization/m6_profiles.json` | 分段整型量化的节点名单 |
| `ros2/occu_deploy_ros/` | Humble 节点与启动文件 |
| `configs/` | 占用网络配置和 Orin 平台描述 |
| `scripts/` | 导出、组装引擎、板端重建 |
| `docs/operators.md` | 哪些算子留在主机、哪些进 TensorRT |

无独立显卡时，可做语法级检查：

```bash
bash scripts/fetch_third_party.sh
bash benchmarks/scripts/ci_host_unit.sh
```

## 许可证

MIT。第三方说明见 `NOTICE`。本仓库不提供数据集和官方权重。
