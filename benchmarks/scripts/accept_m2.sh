#!/usr/bin/env bash
# M2 验收：nusc_like golden 上的 TensorRT VoxelPool plugin fp32/fp16。
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"

STAMP=$(date +%Y%m%d_%H%M%S)
EV="$ROOT/evidence/M2"
GOLDEN="$ROOT/tests/golden/bevpool_nusc_like"
PLUGIN="$ROOT/build/x86-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so"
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
    echo "# M2 evidence manifest"
    echo "timestamp: $STAMP"
    echo "exit_code: $rc"
    echo "git_commit: $(git rev-parse HEAD 2>/dev/null || echo not-a-git-repository)"
    echo "case: tests/golden/bevpool_nusc_like"
    echo "kernel: 1 (segment)"
    echo "legacy_root_json_preserved: evidence/M2_trt_plugin_nusc_like_fp{32,16}.json"
    echo
    echo "# SHA256"
    for file in "$EV"/*_"$STAMP".* "$GOLDEN/manifest.json"; do
      [[ -f "$file" && "$file" != "$manifest" ]] && sha256sum "$file"
    done
  } > "$manifest"
  printf 'M2 acceptance exit=%s -> %s\n' "$rc" "$EV"
  exit "$rc"
}
trap 'write_manifest $?' EXIT

if [[ ! -f "$GOLDEN/manifest.json" ]]; then
  "$CONDA_BIN" run --no-capture-output -n occudeploy \
    python python/occudeploy/gen_golden.py \
      --config configs/bevpool_nusc_like.json --out tests/golden \
      2>&1 | tee "$EV/golden_$STAMP.log"
fi

cmake --preset x86-release \
  -DTENSORRT_INCLUDE_DIR="$TENSORRT_INCLUDE_DIR" \
  -DTENSORRT_LIB_DIR="$TENSORRT_LIB_DIR" \
  2>&1 | tee "$EV/cmake_configure_$STAMP.log"
cmake --build --preset x86-release -j --target voxel_pool_v3_plugin \
  2>&1 | tee "$EV/cmake_build_$STAMP.log"

for precision in fp32 fp16; do
  args=()
  if [[ "$precision" == fp16 ]]; then
    args+=(--fp16)
  fi
  "$CONDA_BIN" run --no-capture-output -n occudeploy \
    python plugins/voxel_pool_v3/tests/test_plugin_trt.py \
      --plugin "$PLUGIN" \
      --golden "$GOLDEN" \
      --kernel 1 \
      "${args[@]}" \
      --json "$EV/trt_plugin_nusc_like_${precision}_$STAMP.json" \
      2>&1 | tee "$EV/trt_plugin_nusc_like_${precision}_$STAMP.log"
done
