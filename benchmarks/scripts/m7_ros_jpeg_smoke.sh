#!/usr/bin/env bash
# M7 extension: ros_jpeg smoke (3 temporal packs from bag JPEG + dump calib).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
STAMP=$(date +%Y%m%d_%H%M%S)
EV="$ROOT/evidence/M7/ros_jpeg_smoke_$STAMP"
mkdir -p "$EV" "$ROOT/evidence/M7/bags"

export TENSORRT_LIB_DIR=${TENSORRT_LIB_DIR:-"$ROOT/third_party/trt_libs"}
export LD_LIBRARY_PATH="${TENSORRT_LIB_DIR}:${LD_LIBRARY_PATH:-}"
export PATH="/usr/local/cuda-12.4/bin:/opt/ros/humble/bin:/usr/bin:/bin:${PATH:-}"

if [[ -n "${CONDA_DEFAULT_ENV:-}" ]]; then
  set +u
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
  conda deactivate >/dev/null 2>&1 || true
  set -u
fi
set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
# shellcheck disable=SC1091
source "$ROOT/install/setup.bash"
set -u

BAG="$ROOT/evidence/M7/bags/hybrid_all_f1_8_$STAMP"
/usr/bin/python3 "$ROOT/scripts/m7_build_rosbag.py" \
  --dump-dir "$ROOT/export/hybrid_io" \
  --start-frame 1 --frames 8 --pack all \
  --out "$BAG" 2>&1 | tee "$EV/rosbag_build.log"
ros2 bag info "$BAG" 2>&1 | tee "$EV/rosbag_info.log"
ln -sfn "$(basename "$BAG")" "$ROOT/evidence/M7/bags/hybrid_all_f1_8_latest"

NODE_LOG="$EV/node_infer.log"
"$ROOT/install/occu_deploy_ros/lib/occu_deploy_ros/occupancy_node" --ros-args \
  -p enable_inference:=true \
  -p input_mode:=ros_jpeg \
  -p hybrid_trigger:=frame_index \
  -p hybrid_io_root:="export/hybrid_io" \
  -p workspace_root:="$ROOT" \
  -p engines_dir:="export/engines_rework/main_ref_depthnet" \
  -p plugin_library:="build/x86-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so" \
  -p stats_log_period_sec:=2.0 \
  >"$NODE_LOG" 2>&1 &
NODE_PID=$!
cleanup() { kill -9 "$NODE_PID" 2>/dev/null || true; wait "$NODE_PID" 2>/dev/null || true; }
trap cleanup EXIT

for i in $(seq 1 90); do
  grep -q "OccPipeline ready" "$NODE_LOG" 2>/dev/null && break
  kill -0 "$NODE_PID" 2>/dev/null || { cat "$NODE_LOG"; exit 1; }
  sleep 1
done
grep -q "OccPipeline ready" "$NODE_LOG"

timeout 120s ros2 topic echo /occu_deploy/grid --once >"$EV/grid_echo.log" 2>&1 &
ECHO_PID=$!
ros2 bag play "$BAG" --rate 1.0 --clock >"$EV/bag_play.log" 2>&1 || true
sleep 5
wait "$ECHO_PID" 2>/dev/null || true

grep -q "infer ok ros_jpeg" "$NODE_LOG"
INFER_OK=$(grep -c "infer ok ros_jpeg" "$NODE_LOG" || true)
test "$INFER_OK" -ge 1

/usr/bin/python3 - "$EV" "$INFER_OK" <<'PY'
import json, sys
from pathlib import Path
ev, n = Path(sys.argv[1]), int(sys.argv[2])
summary = {
  "milestone": "M7",
  "mode": "ros_jpeg_smoke",
  "infer_ok_ros_jpeg": n,
  "input_mode": "ros_jpeg",
  "note": "Images from ROS CompressedImage (3 packs); calib from hybrid_io dump.",
  "pass": n >= 1,
  "evidence_dir": str(ev),
}
(ev / "ros_jpeg_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
raise SystemExit(0 if summary["pass"] else 1)
PY

{
  echo "# M7 ros_jpeg smoke manifest"
  echo "timestamp: $STAMP"
  echo "exit_code: 0"
  echo
  sha256sum "$EV"/* | grep -v manifest.txt || true
} >"$EV/manifest.txt"
echo "M7 ros_jpeg smoke PASS -> $EV"
