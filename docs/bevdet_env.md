# BEVDet reference 环境 recipe

M3 的 PyTorch reference 与 M4 的 PyTorch↔ONNX Runtime 对齐使用独立的
`bevdet` 环境；TensorRT plugin、engine build 和 C++ Runtime 使用
`occudeploy` 环境。两个环境不可混用。

## 已验证版本

- Python 3.8
- PyTorch 1.10.0+cu113 / torchvision 0.11.0+cu113
- MMCV-full 1.5.3、MMDetection 2.25.1、MMSegmentation 0.25.0
- NumPy 1.21.6、Numba 0.53.0、NetworkX 2.2
- ONNX 1.17.0、ONNX Runtime 1.19.2
- BEVDet commit `f71858d02eb0fbd09860150ade67558d7984b1be`

环境创建脚本不会修改已存在的同名环境：

```bash
CONDA_EXE=$HOME/miniconda3/bin/conda \
  bash scripts/create_bevdet_env.sh
```

旧版 PyTorch wheel 自带 CUDA 11.3 runtime；本机扩展编译使用
`/usr/local/cuda-12.4`，已在 RTX 4090 上完成 `bev_pool_v2_ext` import 和真实
推理验证。若在其他机器遇到 CUDA ABI/编译错误，应改用与 torch wheel 匹配的
CUDA 11.3 toolkit，不能把本机组合视为通用保证。

## 外部资产

下载包、解压后的数据和 checkpoint 均在 `.gitignore` 的 `data/` 下，不随仓库
分发。先核查下载包（不解压）：

```bash
bash scripts/m3_extract_assets.sh --check
```

实际解压 mini、metadata、GT 和 mini 图像：

```bash
bash scripts/m3_extract_assets.sh
```

完整 6019 帧验证还需要显式解压约 29 GB 的 trainval 相机图像：

```bash
bash scripts/m3_extract_assets.sh --include-trainval-images
```

脚本以已存在的目标目录作为幂等 sentinel，解压前检查归档路径，且不会替换已有
的非符号链接。不要从不可信来源运行归档。

## 环境边界

```bash
# M3 与 M4 PyTorch↔ORT
conda run -n bevdet python scripts/m4_pt_ort_align.py

# M2 plugin、M4 ONNX checker/TRT build、M5 C++ Runtime
conda run -n occudeploy python scripts/m4_align_and_build_engines.py
```
