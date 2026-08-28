#!/usr/bin/env bash
# Rebuild FP16 and selective-INT8 engines on the target Jetson.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
elif [[ $# -ne 0 ]]; then
  echo "Usage: $0 [--dry-run]" >&2
  exit 2
fi

PYTHON="${OCCUDEPLOY_PYTHON:-python3}"
CALIB="${M9_CALIB_MANIFEST:-$ROOT/export/m6_calib/train_stratified64/manifest.json}"
QROOT="${M9_QUANT_ROOT:-$ROOT/export/m6_quant_m9}"
EROOT="${M9_ENGINES_ROOT:-$ROOT/export/engines_m9}"
LOG_DIR="${M9_LOG_DIR:-$ROOT/evidence/M9/engine_build}"

PLATFORM_JSON="$("$PYTHON" "$ROOT/scripts/m9_detect_platform.py")"
IS_JETSON="$("$PYTHON" -c 'import json,sys; print(str(json.load(sys.stdin)["is_jetson"]).lower())' <<<"$PLATFORM_JSON")"
if [[ "$IS_JETSON" != true && "$DRY_RUN" -ne 1 ]]; then
  echo "REFUSE: M9 engines must be built on a Jetson target; use --dry-run to inspect commands." >&2
  exit 3
fi

commands=(
  "\"$PYTHON\" scripts/build_dynamic_voxel_pool.py --dump-dir \"$ROOT/export/hybrid_io\" --plugin \"$ROOT/build/jetson-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so\" --engine \"$EROOT/fp32/voxel_pool_dynamic_fp32.engine\" --evidence \"$LOG_DIR/voxel_pool_build.json\""
  "\"$PYTHON\" scripts/m6_build_quant_engines.py --variants fp16 --calib-manifest \"$CALIB\" --calib-samples 64 --quant-root \"$QROOT\" --engines-root \"$EROOT\" --iterations 30 --evidence \"$LOG_DIR/fp16_build.json\""
  "\"$PYTHON\" scripts/m6_build_quant_engines.py --variants minmax --segments main_encoder stereo_ref --calib-manifest \"$CALIB\" --calib-samples 64 --quant-root \"$QROOT\" --engines-root \"$EROOT\" --nodes-config quantization/m6_profiles.json --profile-name main_ref --iterations 30 --evidence \"$LOG_DIR/main_ref_build.json\""
  "\"$PYTHON\" scripts/m6_build_quant_engines.py --variants minmax --segments depthnet --calib-manifest \"$CALIB\" --calib-samples 64 --quant-root \"$QROOT\" --engines-root \"$EROOT\" --nodes-config quantization/m6_profiles.json --profile-name depthnet_rollback --variant-tag depthnet_rollback --iterations 30 --evidence \"$LOG_DIR/depthnet_build.json\""
  "\"$PYTHON\" scripts/m6_compose_profile.py --engines-root \"$EROOT\" --out-root \"$EROOT\" --int8-name int8_minmax_n64 --profile-name main_ref_depthnet --segment-source depthnet=int8_minmax_n64_depthnet_rollback --evidence \"$LOG_DIR/profile_main_ref_depthnet.json\""
)

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf '%s\n' "${commands[@]}"
  exit 0
fi

test -f "$CALIB" || {
  echo "Missing calibration manifest: $CALIB" >&2
  exit 4
}
mkdir -p "$QROOT" "$EROOT" "$LOG_DIR"
printf '%s\n' "$PLATFORM_JSON" > "$LOG_DIR/platform.json"

for command in "${commands[@]}"; do
  echo "+ $command"
  eval "$command"
done

"$PYTHON" - "$EROOT" "$PLATFORM_JSON" <<'PY'
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1])
platform = json.loads(sys.argv[2])
profiles = {}
for profile in ("fp16", "main_ref_depthnet"):
    files = {}
    for path in sorted((root / profile).glob("*.engine")):
        files[path.name] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    profiles[profile] = files
payload = {
    "schema_version": 1,
    "built_at": datetime.now(timezone.utc).isoformat(),
    "engine_policy": "built_on_target",
    "profiles": ["fp16", "main_ref_depthnet"],
    "platform": platform,
    "engines": profiles,
}
(root / "M9_ENGINE_PROVENANCE.json").write_text(
    json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
if not platform["is_jetson"] or any(not files for files in profiles.values()):
    raise SystemExit("invalid M9 provenance")
PY

echo "M9_ENGINE_REBUILD_PASS root=$EROOT"
