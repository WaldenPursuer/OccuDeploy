#!/usr/bin/env bash
# 创建与 M3/M4 PyTorch reference 匹配的 legacy BEVDet 环境。
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_NAME=${BEVDET_ENV_NAME:-bevdet}
CONDA_BIN=${CONDA_EXE:-}
if [[ -z "$CONDA_BIN" ]]; then
  for candidate in "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda"; do
    if [[ -x "$candidate" ]]; then
      CONDA_BIN=$candidate
      break
    fi
  done
fi
if [[ -z "$CONDA_BIN" ]] && command -v conda >/dev/null 2>&1; then
  CONDA_BIN=$(command -v conda)
fi
: "${CONDA_BIN:?conda not found; set CONDA_EXE=/path/to/conda}"

if "$CONDA_BIN" run -n "$ENV_NAME" python -V >/dev/null 2>&1; then
  echo "conda environment '$ENV_NAME' already exists; refusing to modify it" >&2
  exit 2
fi
[[ -d "$ROOT/third_party/BEVDet" ]] || {
  echo "missing third_party/BEVDet" >&2
  exit 1
}

"$CONDA_BIN" create -y -n "$ENV_NAME" python=3.8 pip ninja
"$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" \
  pip install torch==1.10.0+cu113 torchvision==0.11.0+cu113 \
    -f https://download.pytorch.org/whl/torch_stable.html
"$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" \
  pip install mmcv-full==1.5.3 \
    -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html
"$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" \
  pip install mmdet==2.25.1 mmsegmentation==0.25.0 \
    "numpy<1.22" "networkx>=2.2,<2.3" numba==0.53.0 \
    lyft_dataset_sdk nuscenes-devkit plyfile scikit-image tensorboard \
    "trimesh>=2.35.39,<2.35.40" \
    onnx==1.17.0 onnxruntime==1.19.2

(
  cd "$ROOT/third_party/BEVDet"
  export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.4}
  export PATH="$CUDA_HOME/bin:$PATH"
  export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.9}
  export FORCE_CUDA=1
  "$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" pip install -v -e . --no-deps
)

"$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" python - <<'PY'
import mmcv
import mmdet
import mmseg
import torch
from mmdet3d.ops.bev_pool_v2 import bev_pool_v2

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("mmcv", mmcv.__version__, "mmdet", mmdet.__version__, "mmseg", mmseg.__version__)
print("bev_pool_v2", bev_pool_v2)
PY
