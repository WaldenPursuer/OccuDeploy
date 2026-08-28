#!/usr/bin/env bash
# M9 acceptance for Jetson Orin NX 16GB Super.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
MODE="${1:---scaffold}"
if [[ "$MODE" != --scaffold && "$MODE" != --full ]]; then
  echo "Usage: $0 [--scaffold|--full]" >&2
  exit 2
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/evidence/M9/${MODE#--}_$STAMP"
BOARD_MEASURED=false
mkdir -p "$OUT"

finish() {
  rc=$?
  trap - EXIT
  {
    echo "# M9 acceptance manifest"
    echo "timestamp: $STAMP"
    echo "mode: $MODE"
    echo "exit_code: $rc"
    echo "target: Jetson Orin NX 16GB Super"
    echo "board_measured: $BOARD_MEASURED"
    python3 - "$OUT" <<'PY'
import hashlib
import sys
from pathlib import Path

root = Path(sys.argv[1])
for path in sorted(root.rglob("*")):
    if path.is_file() and path.name != "manifest.txt":
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path)
PY
  } >"$OUT/manifest.txt"
  echo "M9 acceptance exit=$rc -> $OUT"
  exit "$rc"
}
trap finish EXIT

python3 -m py_compile \
  scripts/m9_platform.py \
  scripts/m9_detect_platform.py \
  scripts/m9_tegrastats_to_csv.py \
  scripts/m9_latency_power_matrix.py

python3 - <<'PY'
import json
from pathlib import Path

config = json.loads(
    Path("configs/jetson_orin_nx_16gb_super.json").read_text()
)
assert config["target"]["module_memory_gib"] == 16
assert config["target"]["cuda_architecture"] == 87
assert config["software"]["production_profile"] == "main_ref_depthnet"
assert config["planned_kpi"]["measured"] is False
assert config["planned_kpi"]["primary"]["l0_p50_max_ms"] == 300.0
assert config["planned_kpi"]["primary"]["peak_unified_memory_max_gib"] == 12.0
print("M9_CONFIG_SCHEMA_PASS")
PY

python3 scripts/m9_detect_platform.py --output "$OUT/platform.json"
BOARD_MEASURED="$(python3 -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["is_jetson"]).lower())' "$OUT/platform.json")"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q \
  tests/test_m9_platform.py \
  tests/test_m9_tegrastats_parser.py \
  2>&1 | tee "$OUT/unit_tests.log"

bash scripts/m9_rebuild_engines.sh --dry-run >"$OUT/rebuild_dry_run.log"
python3 scripts/m9_latency_power_matrix.py \
  --mode 25W=2 \
  --profile fp16=export/engines_m9/fp16 \
  --profile main_ref_depthnet=export/engines_m9/main_ref_depthnet \
  --output "$OUT/matrix_dry_run.json" \
  --dry-run >"$OUT/matrix_plan.log"

if [[ "$MODE" == --scaffold ]]; then
  python3 - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
summary = {
    "target": "Jetson Orin NX 16GB Super",
    "code_ready": True,
    "board_measured": False,
    "pending_hardware": [
        "engine rebuild on sm_87",
        "device FP16/INT8 mIoU",
        "latency/power matrix",
        "30 minute soak and thermal throttling",
        "ROS2 board replay",
    ],
    "pass": True,
}
(out / "scaffold_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("M9_SCAFFOLD_PASS")
PY
  exit 0
fi

python3 - <<'PY'
from pathlib import Path
import sys

sys.path.insert(0, "scripts")
from m9_platform import detect_platform

if not detect_platform()["is_jetson"]:
    raise SystemExit("REFUSE: --full must run on Jetson")
PY

for variable in M9_NVP_15W_MODE_ID M9_NVP_25W_MODE_ID M9_NVP_40W_MODE_ID; do
  [[ "${!variable:-}" =~ ^[0-9]+$ ]] || {
    echo "Set $variable to the mode ID reported by nvpmodel -q --verbose" >&2
    exit 3
  }
done
if [[ "$EUID" -ne 0 ]]; then
  sudo -v
fi

bash scripts/m9_platform_manifest.sh "$OUT/platform_manifest.txt"
cmake --preset jetson-release 2>&1 | tee "$OUT/cmake_configure.log"
cmake --build --preset jetson-release -j"$(nproc)" 2>&1 | tee "$OUT/cmake_build.log"
ctest --preset jetson-release --output-on-failure 2>&1 | tee "$OUT/ctest.log"

M9_LOG_DIR="$OUT/engine_build" bash scripts/m9_rebuild_engines.sh

PRECISION_DUMP="$ROOT/export/m6_compact/val_dev256"
PRECISION_FRAMES=256
if [[ "${M9_PRECISION_FULL:-0}" == 1 ]]; then
  PRECISION_DUMP="$ROOT/export/m6_compact/val_full6019"
  PRECISION_FRAMES=6019
fi
test -f "$PRECISION_DUMP/manifest.json" || {
  echo "Missing board precision inputs: $PRECISION_DUMP" >&2
  exit 4
}
python3 scripts/m6_run_pareto.py \
  --executable build/jetson-release/runtime/occu_infer_e2e \
  --python python3 \
  --dump-dir "$PRECISION_DUMP" \
  --manifest "$PRECISION_DUMP/manifest.json" \
  --plugin build/jetson-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so \
  --frames "$PRECISION_FRAMES" --iterations 30 --max-miou-drop 1.0 \
  --min-latency-gain 0 --min-memory-gain 0 \
  --evidence "$OUT/precision" \
  --profile fp16=export/engines_m9/fp16 \
  --profile main_ref_depthnet=export/engines_m9/main_ref_depthnet \
  2>&1 | tee "$OUT/precision.log"

python3 scripts/m9_latency_power_matrix.py \
  --mode "15W=$M9_NVP_15W_MODE_ID" \
  --mode "25W=$M9_NVP_25W_MODE_ID" \
  --mode "40W=$M9_NVP_40W_MODE_ID" \
  --profile fp16=export/engines_m9/fp16 \
  --profile main_ref_depthnet=export/engines_m9/main_ref_depthnet \
  --output "$OUT/latency_power_matrix.json"

M9_SOAK_OUT="$OUT/soak_25w" \
  bash scripts/m9_soak.sh "${M9_SOAK_SECONDS:-1800}"

python3 - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
matrix = json.loads((out / "latency_power_matrix.json").read_text())
pareto = json.loads((out / "precision/pareto_rework.json").read_text())
selected = [
    row
    for row in matrix["results"]
    if row["mode"] == "25W" and row["profile"] == "main_ref_depthnet"
]
if len(selected) != 1:
    raise SystemExit("missing unique 25W main_ref_depthnet measurement")
row = selected[0]
l0_p50 = float(row["runtime"]["l0_ms"]["p50"])
ram_peak_mb = row["power"]["ram_peak_mb"]
int8 = pareto["profiles"]["main_ref_depthnet"]
checks = {
    "board_measured": bool(matrix["board_measured"]),
    "l0_p50_le_300ms": l0_p50 <= 300.0,
    "miou_drop_le_1": float(int8["miou_drop"]) <= 1.0,
    "ram_peak_le_12gib": ram_peak_mb is not None and ram_peak_mb <= 12 * 1024,
    "soak_pass": json.loads(
        (out / "soak_25w/soak_summary.json").read_text()
    )["pass"],
}
summary = {
    "target": "Jetson Orin NX 16GB Super",
    "board_measured": True,
    "l0_p50_ms": l0_p50,
    "miou_drop": int8["miou_drop"],
    "ram_peak_mb": ram_peak_mb,
    "checks": checks,
    "pass": all(checks.values()),
}
(out / "M9_FULL_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
raise SystemExit(0 if summary["pass"] else 1)
PY

echo "M9_FULL_PASS"
