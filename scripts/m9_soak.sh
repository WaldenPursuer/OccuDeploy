#!/usr/bin/env bash
# Run the 25W selective-INT8 Jetson soak with tegrastats.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DURATION="${1:-1800}"
MODE_ID="${M9_NVP_25W_MODE_ID:-}"
OUT="${M9_SOAK_OUT:-$ROOT/evidence/M9/soak_25w_$(date +%Y%m%d_%H%M%S)}"
BINARY="${M9_RUNTIME_BINARY:-$ROOT/build/jetson-release/runtime/occu_infer_e2e}"
PLUGIN="${M9_PLUGIN:-$ROOT/build/jetson-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so}"
ENGINES="${M9_ENGINES_ROOT:-$ROOT/export/engines_m9}/main_ref_depthnet"
DUMP="${M9_DUMP_DIR:-$ROOT/export/hybrid_io}"

[[ "$DURATION" =~ ^[0-9]+$ ]] && (( DURATION >= 60 )) || {
  echo "duration must be an integer >= 60 seconds" >&2
  exit 2
}
[[ "$MODE_ID" =~ ^[0-9]+$ ]] || {
  echo "Set M9_NVP_25W_MODE_ID to the board's 25W nvpmodel ID." >&2
  exit 3
}
python3 scripts/m9_detect_platform.py | grep -q '"is_jetson": true' || {
  echo "REFUSE: M9 soak must run on Jetson" >&2
  exit 4
}
python3 - "$ENGINES" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from m9_platform import detect_platform

engines = Path(sys.argv[1])
path = engines.parent / "M9_ENGINE_PROVENANCE.json"
if not path.is_file():
    raise SystemExit("Missing target-build engine provenance")
payload = json.loads(path.read_text())
platform = detect_platform()
if (
    payload.get("engine_policy") != "built_on_target"
    or payload.get("platform", {}).get("model") != platform.get("model")
):
    raise SystemExit("Engine provenance does not match this Jetson")
records = payload.get("engines", {}).get("main_ref_depthnet", {})
if not records:
    raise SystemExit("main_ref_depthnet missing from provenance")
for name, record in records.items():
    engine = engines / name
    if (
        not engine.is_file()
        or hashlib.sha256(engine.read_bytes()).hexdigest() != record.get("sha256")
    ):
        raise SystemExit(f"Engine hash mismatch: {engine}")
PY
mkdir -p "$OUT"

if [[ "$EUID" -eq 0 ]]; then
  nvpmodel -m "$MODE_ID"
else
  sudo -n nvpmodel -m "$MODE_ID"
fi
sleep 5

bash scripts/m9_power_sample.sh "$DURATION" "$OUT/telemetry" \
  >"$OUT/power_sample.log" 2>&1 &
POWER_PID=$!
trap 'kill "$POWER_PID" 2>/dev/null || true' EXIT

AGREE_FLAGS=(
  --start-frame 1 --frames 8
  --iterations 100 --input-iterations 10
)
if [[ "${M9_SKIP_AGREEMENT:-0}" == "1" ]]; then
  echo "WARNING: M9_SKIP_AGREEMENT=1 disables dump logits check; soak is not M9-valid." >&2
  AGREE_FLAGS+=( --max-abs-tol 1e9 --agreement-tol 0 --prediction-only )
fi

"$BINARY" \
  --dump-dir "$DUMP" \
  --engines-dir "$ENGINES" \
  --plugin "$PLUGIN" \
  "${AGREE_FLAGS[@]}" \
  --soak-seconds "$DURATION" \
  --json "$OUT/runtime.json" \
  2>&1 | tee "$OUT/runtime.log"

wait "$POWER_PID"
trap - EXIT

python3 - "$OUT/runtime.json" "$OUT/telemetry.csv" <<'PY'
import csv
import json
import sys
from pathlib import Path

runtime = json.loads(Path(sys.argv[1]).read_text())
rows = list(csv.DictReader(Path(sys.argv[2]).open()))
ram = [float(row["ram_used_mb"]) for row in rows if row["ram_used_mb"]]
drift = abs(float(runtime["soak"]["p99_drift_ratio"]))
checks = {
    "runtime_pass": bool(runtime["pass"]),
    "drift_le_10pct": drift <= 0.10,
    "ram_peak_le_12gib": bool(ram) and max(ram) <= 12 * 1024,
    "telemetry_present": bool(rows),
}
summary = {
    "board_measured": True,
    "duration_seconds": runtime["soak"]["seconds"],
    "p99_drift_ratio": runtime["soak"]["p99_drift_ratio"],
    "ram_peak_mb": max(ram) if ram else None,
    "checks": checks,
    "pass": all(checks.values()),
}
path = Path(sys.argv[1]).with_name("soak_summary.json")
path.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
raise SystemExit(0 if summary["pass"] else 1)
PY

echo "M9_SOAK_PASS out=$OUT"
