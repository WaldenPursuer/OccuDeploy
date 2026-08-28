# 参考环境

PyTorch 参考图与 TensorRT/C++ 构建使用不同 conda 环境，不可混用。

| 环境 | 用途 | 主要版本 |
|---|---|---|
| `bevdet` | 上游模型前向 | Python 3.8，PyTorch 1.10.0+cu113，MMCV-full 1.5.3，MMDetection 2.25.1 |
| `occudeploy` | 插件、ONNX、TRT、Runtime | Python 3.10，torch cu124，TensorRT 11.x pip |

```bash
CONDA_EXE=$HOME/miniconda3/bin/conda bash scripts/create_bevdet_env.sh
```

BEVDet 固定 commit 见 `scripts/fetch_third_party.sh`。扩展编译使用本机 CUDA toolkit，须与对应 torch wheel 的 CUDA 主版本兼容。
