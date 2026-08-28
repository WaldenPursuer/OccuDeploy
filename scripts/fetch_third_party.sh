#!/usr/bin/env bash
# Fetch pinned third-party sources required by OccuDeploy.
# Usage: bash scripts/fetch_third_party.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="$ROOT/third_party"
mkdir -p "$TP"

BEVDET_URL="${BEVDET_URL:-https://github.com/HuangJunJie2017/BEVDet.git}"
BEVDET_COMMIT="${BEVDET_COMMIT:-f71858d02eb0fbd09860150ade67558d7984b1be}"
TRT_OSS_URL="${TRT_OSS_URL:-https://github.com/NVIDIA/TensorRT.git}"
TRT_OSS_BRANCH="${TRT_OSS_BRANCH:-release/11.1}"

clone_or_update() {
  local url="$1" dir="$2" ref="$3" mode="$4"
  if [[ ! -d "$dir/.git" ]]; then
    git clone --filter=blob:none "$url" "$dir"
  fi
  git -C "$dir" fetch --all --tags
  if [[ "$mode" == "commit" ]]; then
    git -C "$dir" checkout --detach "$ref"
  else
    git -C "$dir" checkout "$ref"
    git -C "$dir" pull --ff-only || true
  fi
}

clone_or_update "$BEVDET_URL" "$TP/BEVDet" "$BEVDET_COMMIT" commit
clone_or_update "$TRT_OSS_URL" "$TP/TensorRT-OSS" "$TRT_OSS_BRANCH" branch

# Optional: link TensorRT pip libs for CMake
PY="${OCCUDEPLOY_PYTHON:-python3}"
if "$PY" -c "import tensorrt" >/dev/null 2>&1; then
  TRT_DIR="$("$PY" - <<'PY'
import pathlib, tensorrt
print(pathlib.Path(tensorrt.__file__).resolve().parent)
PY
)"
  mkdir -p "$TP/trt_libs"
  ln -sfn "$TRT_DIR" "$TP/trt_libs/tensorrt_libs"
  echo "Linked TensorRT libs -> $TP/trt_libs/tensorrt_libs"
fi

echo "BEVDet @ $(git -C "$TP/BEVDet" rev-parse HEAD)"
echo "TensorRT-OSS @ $(git -C "$TP/TensorRT-OSS" rev-parse --short HEAD) ($TRT_OSS_BRANCH)"
echo "DONE"
