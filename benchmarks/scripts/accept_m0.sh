#!/usr/bin/env bash
# M0 验收：硬件/工具链/conda 清单 + CMake configure/build/ctest。
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"

STAMP=$(date +%Y%m%d_%H%M%S)
EV="$ROOT/evidence/M0"
mkdir -p "$EV"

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

CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.4}
export PATH="$CUDA_HOME/bin:$PATH"
export TENSORRT_INCLUDE_DIR=${TENSORRT_INCLUDE_DIR:-"$ROOT/third_party/TensorRT-OSS/include"}
export TENSORRT_LIB_DIR=${TENSORRT_LIB_DIR:-"$ROOT/third_party/trt_libs"}

write_manifest() {
  local rc=$1
  local manifest="$EV/manifest_$STAMP.txt"
  trap - EXIT
  {
    echo "# M0 evidence manifest"
    echo "timestamp: $STAMP"
    echo "exit_code: $rc"
    echo "git_commit: $(git rev-parse HEAD 2>/dev/null || echo not-a-git-repository)"
    echo "cuda_home: $CUDA_HOME"
    echo "tensorrt_include_dir: $TENSORRT_INCLUDE_DIR"
    echo "tensorrt_lib_dir: $TENSORRT_LIB_DIR"
    echo
    echo "# SHA256"
    for file in "$EV"/*_"$STAMP".*; do
      [[ -f "$file" && "$file" != "$manifest" ]] && sha256sum "$file"
    done
  } > "$manifest"
  printf 'M0 acceptance exit=%s -> %s\n' "$rc" "$EV"
  exit "$rc"
}
trap 'write_manifest $?' EXIT

echo "== [1/6] NVIDIA GPU =="
nvidia-smi | tee "$EV/nvidia_smi_$STAMP.log"

echo "== [2/6] CUDA compiler =="
"$CUDA_HOME/bin/nvcc" --version | tee "$EV/nvcc_$STAMP.log"

echo "== [3/6] conda environments =="
{
  "$CONDA_BIN" --version
  "$CONDA_BIN" env list
  echo
  echo "# occudeploy explicit package export"
  "$CONDA_BIN" list -n occudeploy --explicit
} | tee "$EV/conda_env_$STAMP.log"

echo "== [4/6] TensorRT / torch =="
"$CONDA_BIN" run --no-capture-output -n occudeploy python - <<'PY' \
  | tee "$EV/python_runtime_$STAMP.log"
import json
import onnx
import tensorrt
import torch

print(json.dumps({
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "tensorrt": tensorrt.__version__,
    "onnx": onnx.__version__,
}, indent=2))
PY

echo "== [5/6] CMake configure/build =="
cmake --preset x86-release \
  -DTENSORRT_INCLUDE_DIR="$TENSORRT_INCLUDE_DIR" \
  -DTENSORRT_LIB_DIR="$TENSORRT_LIB_DIR" \
  2>&1 | tee "$EV/cmake_configure_$STAMP.log"
cmake --build --preset x86-release -j \
  2>&1 | tee "$EV/cmake_build_$STAMP.log"

echo "== [6/6] CTest =="
ctest --preset x86-release --output-on-failure \
  2>&1 | tee "$EV/ctest_$STAMP.log"
