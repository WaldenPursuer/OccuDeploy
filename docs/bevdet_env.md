# 参考环境

上游 PyTorch 参考网络与 TensorRT、C++ 构建使用两套 Conda 环境，不要混用。

| 环境名 | 用途 | 主要版本 |
|---|---|---|
| `bevdet` | 上游模型前向 | Python 3.8，PyTorch 1.10.0（CUDA 11.3），MMCV 1.5.3，MMDetection 2.25.1 |
| `occudeploy` | 插件、ONNX、TensorRT、运行时 | Python 3.10，CUDA 12.4 版 PyTorch，TensorRT 11 的 pip 包 |

```bash
CONDA_EXE=$HOME/miniconda3/bin/conda bash scripts/create_bevdet_env.sh
```

BEVDet 的固定提交见 `scripts/fetch_third_party.sh`。编译本机扩展时使用的 CUDA 工具包，需要与对应 PyTorch 安装包的 CUDA 主版本兼容。
