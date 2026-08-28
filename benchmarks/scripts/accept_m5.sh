#!/usr/bin/env bash
# M5 full C++/CUDA/TensorRT acceptance.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
MODE=${1:---quick}
if [[ "$MODE" != --quick && "$MODE" != --full ]]; then
  echo "Usage: $0 [--quick|--full]" >&2
  exit 2
fi
STAMP=$(date +%Y%m%d_%H%M%S)
EV="$ROOT/evidence/M5/accept_$STAMP"
mkdir -p "$EV"
CONDA_BIN=${CONDA_EXE:-"$HOME/miniconda3/bin/conda"}
PLUGIN="$ROOT/build/x86-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so"
SOAK_SECONDS=0
[[ "$MODE" == --full ]] && SOAK_SECONDS=1800

finish() {
  rc=$?
  trap - EXIT
  {
    echo "# M5 acceptance manifest"
    echo "timestamp: $STAMP"
    echo "mode: $MODE"
    echo "exit_code: $rc"
    echo "d5_ncu: H/ERR_NVGPUCTRPERM"
    echo "duplicate_scene_boundary_frame_0: diagnostic-only"
    echo "accepted_frames: frame_0001..frame_0008"
    echo
    for file in "$EV"/*; do
      [[ -f "$file" && "$file" != "$EV/manifest.txt" ]] && sha256sum "$file"
    done
  } > "$EV/manifest.txt"
  echo "M5 acceptance exit=$rc -> $EV"
  exit "$rc"
}
trap finish EXIT

if [[ "$MODE" == --full ]]; then
  "$CONDA_BIN" run --no-capture-output -n bevdet \
    python scripts/m5_hybrid_occ_pipeline.py --num 9 \
    2>&1 | tee "$EV/phase_a.log"
  "$CONDA_BIN" run --no-capture-output -n occudeploy \
    python scripts/build_m5_full_engines.py \
    2>&1 | tee "$EV/engine_build.log"
fi

"$CONDA_BIN" run --no-capture-output -n occudeploy \
  python scripts/validate_m5_contract.py \
  2>&1 | tee "$EV/contract.log"
"$CONDA_BIN" run --no-capture-output -n occudeploy \
  python scripts/build_dynamic_voxel_pool.py \
  2>&1 | tee "$EV/dynamic_voxel.log"

cmake --preset x86-release 2>&1 | tee "$EV/cmake_configure.log"
cmake --build --preset x86-release -j 2>&1 | tee "$EV/cmake_build.log"

build/x86-release/runtime/occu_preprocess_validate \
  export/hybrid_io/frame_0001 2>&1 | tee "$EV/preprocess.log"

for frame in export/hybrid_io/frame_000{1..8}; do
  build/x86-release/runtime/occu_geometry_validate \
    "$frame"
done 2>&1 | tee "$EV/geometry_golden.log"

build/x86-release/runtime/occu_infer_e2e \
  --dump-dir export/hybrid_io \
  --engines-dir export/engines \
  --plugin "$PLUGIN" \
  --start-frame 1 --frames 8 --iterations 20 --input-iterations 3 \
  --soak-seconds "$SOAK_SECONDS" \
  --json "$EV/cpp_e2e.json" \
  2>&1 | tee "$EV/cpp_e2e.log"

ctest --preset x86-release --output-on-failure \
  2>&1 | tee "$EV/ctest.log"

# Fault injection: each case must fail cleanly (nonzero), never crash/hang.
if build/x86-release/runtime/occu_infer_e2e \
    --dump-dir export/hybrid_io --engines-dir /does/not/exist \
    --plugin "$PLUGIN" --frames 1 --iterations 0 --input-iterations 0 \
    >"$EV/fault_missing_engine.log" 2>&1; then
  echo "missing-engine fault unexpectedly succeeded" >&2
  exit 1
fi
if build/x86-release/runtime/occu_infer_e2e \
    --dump-dir export/hybrid_io --engines-dir export/engines \
    --plugin /does/not/exist.so --frames 1 --iterations 0 --input-iterations 0 \
    >"$EV/fault_missing_plugin.log" 2>&1; then
  echo "missing-plugin fault unexpectedly succeeded" >&2
  exit 1
fi
if build/x86-release/runtime/occu_infer_e2e \
    --dump-dir /does/not/exist --engines-dir export/engines \
    --plugin "$PLUGIN" --frames 1 --iterations 0 --input-iterations 0 \
    >"$EV/fault_bad_input.log" 2>&1; then
  echo "bad-input fault unexpectedly succeeded" >&2
  exit 1
fi

if [[ "$MODE" == --full ]] && command -v nsys >/dev/null 2>&1; then
  nsys profile --force-overwrite=true --trace=cuda,nvtx,osrt --sample=none \
    -o "$EV/nsys_full_cpp" build/x86-release/runtime/occu_infer_e2e \
    --dump-dir export/hybrid_io --engines-dir export/engines \
    --plugin "$PLUGIN" --start-frame 1 --frames 1 --iterations 1 \
    --input-iterations 0 --json "$EV/nsys_full_cpp.json" \
    2>&1 | tee "$EV/nsys_full_cpp.log"
  nsys stats --report nvtx_sum "$EV/nsys_full_cpp.nsys-rep" \
    >"$EV/nsys_nvtx_summary.txt"
fi

echo "M5_ACCEPT_PASS"
