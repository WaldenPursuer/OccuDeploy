#!/usr/bin/env bash
# Capture tegrastats and convert it to a stable CSV.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DURATION="${1:-60}"
PREFIX="${2:-$ROOT/evidence/M9/power_$(date +%Y%m%d_%H%M%S)}"
INTERVAL_MS="${M9_TEGRASTATS_INTERVAL_MS:-1000}"
RAW="${PREFIX}.tegrastats.log"
CSV="${PREFIX}.csv"

[[ "$DURATION" =~ ^[0-9]+$ ]] && (( DURATION > 0 )) || {
  echo "duration must be a positive integer" >&2
  exit 2
}
command -v tegrastats >/dev/null || {
  echo "tegrastats not found; this script must run on Jetson" >&2
  exit 3
}
mkdir -p "$(dirname "$PREFIX")"

set +e
timeout --signal=INT --kill-after=5 "$DURATION" \
  tegrastats --interval "$INTERVAL_MS" > "$RAW" 2>&1
rc=$?
set -e
if [[ "$rc" -ne 0 && "$rc" -ne 124 && "$rc" -ne 130 ]]; then
  echo "tegrastats failed: rc=$rc" >&2
  exit "$rc"
fi

python3 "$ROOT/scripts/m9_tegrastats_to_csv.py" "$RAW" "$CSV"
echo "M9_POWER_SAMPLE_PASS raw=$RAW csv=$CSV"
