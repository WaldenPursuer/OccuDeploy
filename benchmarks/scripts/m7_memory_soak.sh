#!/usr/bin/env bash
# M7 extension: 30–60 min RSS / GPU memory soak under bag loop playback.
#
# Usage:
#   bash benchmarks/scripts/m7_memory_soak.sh [duration_sec]
# Default duration: 1800 (30 min).
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
DURATION_SEC=${1:-1800}
SAMPLE_SEC=${SAMPLE_SEC:-5}

STAMP=$(date +%Y%m%d_%H%M%S)
EV="$ROOT/evidence/M7/soak_${DURATION_SEC}s_$STAMP"
mkdir -p "$EV"

export TENSORRT_INCLUDE_DIR=${TENSORRT_INCLUDE_DIR:-"$ROOT/third_party/TensorRT-OSS/include"}
export TENSORRT_LIB_DIR=${TENSORRT_LIB_DIR:-"$ROOT/third_party/trt_libs"}
export LD_LIBRARY_PATH="${TENSORRT_LIB_DIR}:${LD_LIBRARY_PATH:-}"
export CUDAToolkit_ROOT=${CUDAToolkit_ROOT:-/usr/local/cuda-12.4}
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

BAG="$ROOT/evidence/M7/bags/hybrid_f1_8_latest"
if [[ ! -d "$BAG" ]]; then
  echo "missing bag $BAG — rebuild with m7_build_rosbag.py" >&2
  exit 1
fi
if [[ ! -x "$ROOT/install/occu_deploy_ros/lib/occu_deploy_ros/occupancy_node" ]]; then
  echo "missing occupancy_node — run accept_m7.sh --smoke once first" >&2
  exit 1
fi

NODE_LOG="$EV/node.log"
CSV="$EV/memory_samples.csv"
echo "ts_unix,elapsed_sec,rss_kb,gpu_mem_mib,infer_ok_grep,published_hint" >"$CSV"

NODE_PID=""
cleanup() {
  if [[ -n "${NODE_PID}" ]]; then
    kill "$NODE_PID" 2>/dev/null || true
    sleep 1
    kill -9 "$NODE_PID" 2>/dev/null || true
    wait "$NODE_PID" 2>/dev/null || true
  fi
  pkill -f 'ros2 bag play' 2>/dev/null || true
}
trap cleanup EXIT

echo "== M7 memory soak ${DURATION_SEC}s -> $EV =="
# Launch the component binary directly (ros2-run wrapper RSS is misleading).
"$ROOT/install/occu_deploy_ros/lib/occu_deploy_ros/occupancy_node" --ros-args \
  -p enable_inference:=true \
  -p input_mode:=hybrid_io \
  -p hybrid_trigger:=frame_index \
  -p hybrid_io_root:="export/hybrid_io" \
  -p workspace_root:="$ROOT" \
  -p engines_dir:="export/engines_rework/main_ref_depthnet" \
  -p plugin_library:="build/x86-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so" \
  -p stats_log_period_sec:=10.0 \
  >"$NODE_LOG" 2>&1 &
NODE_PID=$!

for i in $(seq 1 120); do
  if grep -q "OccPipeline ready" "$NODE_LOG" 2>/dev/null; then
    break
  fi
  if ! kill -0 "$NODE_PID" 2>/dev/null; then
    echo "node died during load" >&2
    tail -n 80 "$NODE_LOG" >&2 || true
    exit 1
  fi
  sleep 1
done
if ! grep -q "OccPipeline ready" "$NODE_LOG"; then
  echo "timeout waiting for OccPipeline" >&2
  exit 1
fi

START=$(date +%s)
END=$((START + DURATION_SEC))
PLAY_LOG="$EV/bag_loop.log"
: >"$PLAY_LOG"

rss_of() {
  local pid=$1
  if [[ -r "/proc/$pid/status" ]]; then
    awk '/^VmRSS:/ {print $2}' "/proc/$pid/status"
  else
    echo 0
  fi
}

# Background bag looper (must not block the sampler).
stdbuf -oL bash -c "
  end=$END
  bag='$BAG'
  log='$PLAY_LOG'
  while [[ \$(date +%s) -lt \$end ]]; do
    ros2 bag play \"\$bag\" --rate 1.0 --clock >>\"\$log\" 2>&1 || true
    sleep 0.2
  done
" &
PLAY_PID=$!

while [[ $(date +%s) -lt $END ]]; do
  NOW=$(date +%s)
  ELAPSED=$((NOW - START))
  RSS=$(rss_of "$NODE_PID")
  GPU=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || echo 0)
  INFER_OK=$(grep -c 'infer ok' "$NODE_LOG" 2>/dev/null || echo 0)
  PUB=""
  if STAT_LINE=$(grep -E 'stats:.*published=' "$NODE_LOG" 2>/dev/null | tail -1); then
    PUB=$(sed -n 's/.*published=\([0-9]*\).*/\1/p' <<<"$STAT_LINE" || true)
  fi
  echo "${NOW},${ELAPSED},${RSS},${GPU},${INFER_OK},${PUB}" >>"$CSV"
  if ! kill -0 "$NODE_PID" 2>/dev/null; then
    echo "node died at elapsed=${ELAPSED}s" >&2
    exit 1
  fi
  sleep "$SAMPLE_SEC"
done

kill "$PLAY_PID" 2>/dev/null || true
wait "$PLAY_PID" 2>/dev/null || true
pkill -f "ros2 bag play" 2>/dev/null || true
sleep 2

/usr/bin/python3 - "$CSV" "$NODE_LOG" "$EV" "$DURATION_SEC" <<'PY'
import csv, json, sys
from pathlib import Path
csv_path, node_log, ev, duration = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
rows = list(csv.DictReader(csv_path.open()))
rss = [int(r["rss_kb"]) for r in rows]
gpu = [int(float(r["gpu_mem_mib"])) for r in rows]
infer_ok = int(rows[-1]["infer_ok_grep"]) if rows else 0
log = node_log.read_text(encoding="utf-8", errors="replace")
infer_fail = log.count("infer_fail=")  # rough
# parse last stats infer_fail if present
import re
fails = [int(m) for m in re.findall(r"infer_fail=([0-9]+)", log)]
last_fail = fails[-1] if fails else None
rss0, rss1 = rss[0], rss[-1]
gpu0, gpu1 = gpu[0], gpu[-1]
# Allow modest growth; flag if RSS grows >25% and >200MB absolute
rss_growth = rss1 - rss0
gpu_growth = gpu1 - gpu0
rss_pct = (rss_growth / rss0 * 100.0) if rss0 else 0.0
leak_suspect = rss_growth > 200 * 1024 and rss_pct > 25.0
summary = {
  "milestone": "M7",
  "mode": "memory_soak",
  "duration_sec": duration,
  "samples": len(rows),
  "rss_kb_start": rss0,
  "rss_kb_end": rss1,
  "rss_kb_delta": rss_growth,
  "rss_growth_pct": round(rss_pct, 3),
  "gpu_mem_mib_start": gpu0,
  "gpu_mem_mib_end": gpu1,
  "gpu_mem_mib_delta": gpu_growth,
  "infer_ok_log_lines": infer_ok,
  "last_infer_fail_counter": last_fail,
  "leak_suspect": leak_suspect,
  "pass": (not leak_suspect) and infer_ok > 0 and (last_fail in (None, 0)),
  "evidence_dir": str(ev),
}
(ev / "soak_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
if not summary["pass"]:
  raise SystemExit("soak gate failed")
PY

{
  echo "# M7 memory soak manifest"
  echo "timestamp: $STAMP"
  echo "duration_sec: $DURATION_SEC"
  echo "exit_code: 0"
  echo
  sha256sum "$EV"/* | grep -v manifest.txt || true
} >"$EV/manifest.txt"

echo "M7 soak PASS -> $EV"
