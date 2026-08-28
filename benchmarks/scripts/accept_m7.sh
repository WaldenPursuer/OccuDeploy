#!/usr/bin/env bash
# M7 acceptance: scaffold (no GPU) | smoke (OccPipeline + bag) | full (+QoS soak)
#
# Usage:
#   bash benchmarks/scripts/accept_m7.sh --scaffold
#   bash benchmarks/scripts/accept_m7.sh --smoke
#   bash benchmarks/scripts/accept_m7.sh --full
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
MODE=${1:---scaffold}
case "$MODE" in
  --scaffold|--smoke|--full) ;;
  *)
    echo "Usage: $0 --scaffold|--smoke|--full" >&2
    exit 2
    ;;
esac

STAMP=$(date +%Y%m%d_%H%M%S)
EV="$ROOT/evidence/M7/${MODE#--}_$STAMP"
mkdir -p "$EV" "$ROOT/evidence/M7/bags"

export TENSORRT_INCLUDE_DIR=${TENSORRT_INCLUDE_DIR:-"$ROOT/third_party/TensorRT-OSS/include"}
export TENSORRT_LIB_DIR=${TENSORRT_LIB_DIR:-"$ROOT/third_party/trt_libs"}
export LD_LIBRARY_PATH="${TENSORRT_LIB_DIR}:${LD_LIBRARY_PATH:-}"
export CUDAToolkit_ROOT=${CUDAToolkit_ROOT:-/usr/local/cuda}

NODE_PID=""
ECHO_PID=""
FAIL_RC=0

cleanup_jobs() {
  if [[ -n "${ECHO_PID}" ]]; then
    kill "$ECHO_PID" 2>/dev/null || true
    wait "$ECHO_PID" 2>/dev/null || true
    ECHO_PID=""
  fi
  if [[ -n "${NODE_PID}" ]]; then
    kill "$NODE_PID" 2>/dev/null || true
    wait "$NODE_PID" 2>/dev/null || true
    NODE_PID=""
  fi
}

fail() {
  FAIL_RC=$1
  exit "$1"
}

finish() {
  local rc=$?
  if [[ "$FAIL_RC" -ne 0 ]]; then
    rc=$FAIL_RC
  fi
  trap - EXIT
  cleanup_jobs
  {
    echo "# M7 acceptance manifest"
    echo "timestamp: $STAMP"
    echo "mode: $MODE"
    echo "exit_code: $rc"
    echo "workspace: $ROOT"
    echo
    for file in "$EV"/*; do
      [[ -f "$file" && "$file" != "$EV/manifest.txt" ]] && sha256sum "$file"
    done
  } >"$EV/manifest.txt"
  echo "M7 ${MODE#--} exit=$rc -> $EV"
  exit "$rc"
}
trap finish EXIT

# Prefer system Python for ament/colcon (conda env breaks catkin_pkg/pyparsing).
if [[ -n "${CONDA_DEFAULT_ENV:-}" ]]; then
  set +u
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
  conda deactivate >/dev/null 2>&1 || true
  set -u
fi
export PATH="/usr/local/cuda/bin:/opt/ros/humble/bin:/usr/bin:/bin:${PATH:-}"
export PYTHON_EXECUTABLE=/usr/bin/python3

set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
set -u

WITH_RUNTIME=OFF
CMAKE_EXTRA=()
if [[ "$MODE" != --scaffold ]]; then
  WITH_RUNTIME=ON
  CMAKE_EXTRA+=(
    -DOCCUDEPLOY_WITH_RUNTIME=ON
    -DOCCUDEPLOY_ROOT="$ROOT"
    -DTENSORRT_INCLUDE_DIR="$TENSORRT_INCLUDE_DIR"
    -DTENSORRT_LIB_DIR="$TENSORRT_LIB_DIR"
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc
    -DCMAKE_CUDA_ARCHITECTURES=87\;89
  )
  if [[ ! -f "$ROOT/build/x86-release/runtime/liboccu_runtime.a" ]]; then
    echo "missing liboccu_runtime.a - build x86-release runtime first" >&2
    fail 1
  fi
  if [[ ! -d "$ROOT/export/engines_rework/main_ref_depthnet" ]]; then
    echo "missing main_ref_depthnet engines" >&2
    fail 1
  fi
fi

echo "== colcon build occu_deploy_ros (WITH_RUNTIME=$WITH_RUNTIME) =="
rm -rf "$ROOT/build/occu_deploy_ros" "$ROOT/install/occu_deploy_ros" 2>/dev/null || true
colcon build \
  --base-paths ros2 \
  --packages-select occu_deploy_ros \
  --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 "${CMAKE_EXTRA[@]}" \
  --event-handlers console_direct+ \
  2>&1 | tee "$EV/colcon_build.log"

set +u
# shellcheck disable=SC1091
source "$ROOT/install/setup.bash"
set -u

echo "== install layout checks =="
{
  echo "share_dir=$(ros2 pkg prefix occu_deploy_ros)/share/occu_deploy_ros"
  ros2 pkg executables occu_deploy_ros
  test -f "$(ros2 pkg prefix occu_deploy_ros)/share/occu_deploy_ros/launch/occupancy.launch.py"
  test -f "$(ros2 pkg prefix occu_deploy_ros)/share/occu_deploy_ros/launch/playback.launch.py"
  test -f "$(ros2 pkg prefix occu_deploy_ros)/share/occu_deploy_ros/config/params_main_ref_depthnet.yaml"
  test -f "$(ros2 pkg prefix occu_deploy_ros)/share/occu_deploy_ros/rviz/occu_deploy.rviz"
  echo "layout_ok=1"
} 2>&1 | tee "$EV/layout_check.log"

echo "== build deterministic rosbag from hybrid_io =="
BAG="$ROOT/evidence/M7/bags/hybrid_f1_8_$STAMP"
/usr/bin/python3 "$ROOT/scripts/m7_build_rosbag.py" \
  --dump-dir "$ROOT/export/hybrid_io" \
  --start-frame 1 --frames 8 \
  --out "$BAG" \
  2>&1 | tee "$EV/rosbag_build.log"
ros2 bag info "$BAG" 2>&1 | tee "$EV/rosbag_info.log"
ln -sfn "$(basename "$BAG")" "$ROOT/evidence/M7/bags/hybrid_f1_8_latest"

if [[ "$MODE" == --scaffold ]]; then
  echo "== parameter surface (dry node, 3s, no bag traffic) =="
  timeout 3s ros2 run occu_deploy_ros occupancy_node --ros-args \
    -p enable_inference:=false \
    -p engines_dir:="export/engines_rework/main_ref_depthnet" \
    >"$EV/node_boot.log" 2>&1 || true
  if ! grep -q "no engine load" "$EV/node_boot.log"; then
    echo "node boot log missing expected banner" >&2
    cat "$EV/node_boot.log" >&2 || true
    fail 1
  fi
  if grep -qiE "tensorrt|nvinfer|engine load success|OccPipeline ready" "$EV/node_boot.log"; then
    echo "unexpected engine activity in scaffold boot" >&2
    fail 1
  fi
  /usr/bin/python3 - "$EV" <<'PY' >"$EV/scaffold_summary.json"
import json, sys
from pathlib import Path
ev = Path(sys.argv[1])
print(json.dumps({
  "milestone": "M7",
  "mode": "scaffold",
  "evidence_dir": str(ev),
  "gpu_inference": False,
  "live_smoke": False,
  "colcon_ok": True,
  "rosbag_tool": True,
  "default_profile": "main_ref_depthnet",
  "enable_inference_default": False,
}, indent=2))
PY
  echo "M7 scaffold gates passed."
  exit 0
fi

# ---- smoke / full: live inference ----
echo "== live smoke: node + bag play =="
NODE_LOG="$EV/node_infer.log"
BAG_LOG="$EV/bag_play.log"
GRID_LOG="$EV/grid_echo.log"

ros2 run occu_deploy_ros occupancy_node --ros-args \
  -p enable_inference:=true \
  -p input_mode:=hybrid_io \
  -p hybrid_trigger:=frame_index \
  -p hybrid_io_root:="export/hybrid_io" \
  -p workspace_root:="$ROOT" \
  -p engines_dir:="export/engines_rework/main_ref_depthnet" \
  -p plugin_library:="build/x86-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so" \
  -p stats_log_period_sec:=2.0 \
  >"$NODE_LOG" 2>&1 &
NODE_PID=$!

for i in $(seq 1 120); do
  if grep -q "OccPipeline ready" "$NODE_LOG" 2>/dev/null; then
    break
  fi
  if ! kill -0 "$NODE_PID" 2>/dev/null; then
    echo "node died during engine load" >&2
    cat "$NODE_LOG" >&2 || true
    fail 1
  fi
  sleep 1
done
if ! grep -q "OccPipeline ready" "$NODE_LOG"; then
  echo "timeout waiting for OccPipeline ready" >&2
  tail -n 80 "$NODE_LOG" >&2 || true
  fail 1
fi

timeout 180s ros2 topic echo /occu_deploy/grid --once >"$GRID_LOG" 2>&1 &
ECHO_PID=$!

PLAY_RATE=1.0
if [[ "$MODE" == --full ]]; then
  PLAY_RATE=2.0
fi

ros2 bag play "$BAG" --rate "$PLAY_RATE" --clock >"$BAG_LOG" 2>&1 || true
sleep 5
wait "$ECHO_PID" 2>/dev/null || true
ECHO_PID=""

if ! grep -q "infer ok" "$NODE_LOG"; then
  echo "no successful inference logged" >&2
  tail -n 120 "$NODE_LOG" >&2 || true
  fail 1
fi
INFER_OK=$(grep -c "infer ok" "$NODE_LOG" || true)

if ! /usr/bin/python3 - "$GRID_LOG" "$EV" "$INFER_OK" <<'PY'
import json, re, sys
from pathlib import Path
grid_log, ev, infer_ok = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
text = grid_log.read_text(encoding="utf-8", errors="replace") if grid_log.exists() else ""
occ = len(re.findall(r"(?m)^\s*-?\s*100\s*$", text))
free = len(re.findall(r"(?m)^\s*-?\s*0\s*$", text))
unk = len(re.findall(r"(?m)^\s*-?\s*-1\s*$", text))
summary = {
  "milestone": "M7",
  "mode": "smoke",
  "evidence_dir": str(ev),
  "gpu_inference": True,
  "live_smoke": True,
  "infer_ok_log_lines": infer_ok,
  "grid_echo_occupied_hits": occ,
  "grid_echo_free_hits": free,
  "grid_echo_unknown_hits": unk,
  "grid_echo_bytes": len(text),
  "default_profile": "main_ref_depthnet",
  "input_mode": "hybrid_io",
  "hybrid_trigger": "frame_index",
}
(ev / "smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
if infer_ok < 1:
  raise SystemExit("infer_ok < 1")
if len(text) < 50:
  raise SystemExit("grid echo too short / missing")
PY
then
  fail 1
fi

if [[ "$MODE" == --full ]]; then
  echo "== F3 QoS soak: replay bag loop at high rate =="
  for _loop in 1 2; do
    ros2 bag play "$BAG" --rate 4.0 --clock >>"$EV/bag_soak.log" 2>&1 || true
  done
  sleep 3
  grep -E "stats:|infer ok" "$NODE_LOG" | tail -n 60 >"$EV/qos_stats_tail.log" || true
  if ! /usr/bin/python3 - "$NODE_LOG" "$EV" <<'PY'
import json, re, sys
from pathlib import Path
log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
ev = Path(sys.argv[2])
stats = [ln for ln in log.splitlines() if "stats:" in ln]
infer_ok = len(re.findall(r"infer ok", log))
last = stats[-1] if stats else ""
def grab(name):
  m = re.search(rf"{name}=([0-9]+)", last)
  return int(m.group(1)) if m else None
out = {
  "milestone": "M7",
  "mode": "full",
  "infer_ok_log_lines": infer_ok,
  "stats_lines": len(stats),
  "last_stats": last,
  "cam_q_overwritten": grab("cam_q_overwritten"),
  "infer_q_overwritten": grab("infer_q_overwritten"),
  "dropped_sync": grab("dropped_sync"),
  "cam_groups_seen": grab("cam_groups_seen"),
  "note": "QoS overwrite expected under rate>1 playback; not a failure.",
}
(ev / "full_summary.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
if infer_ok < 1:
  raise SystemExit("full mode requires infer_ok >= 1")
PY
  then
    fail 1
  fi
fi

cleanup_jobs
FAIL_RC=0
echo "M7 ${MODE#--} gates passed."
