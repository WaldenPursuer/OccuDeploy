#!/usr/bin/env bash
# Collect a reproducible Jetson software/hardware manifest.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/evidence/M9/platform_manifest.txt}"
mkdir -p "$(dirname "$OUT")"

{
  echo "# OccuDeploy M9 platform manifest"
  echo "timestamp_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo
  python3 "$ROOT/scripts/m9_detect_platform.py"
  echo
  echo "## uname"
  uname -a
  echo
  echo "## os-release"
  sed -n '1,20p' /etc/os-release 2>/dev/null || true
  echo
  echo "## Jetson Linux"
  sed -n '1,5p' /etc/nv_tegra_release 2>/dev/null || echo "not-present"
  echo
  echo "## nvpmodel"
  nvpmodel -q --verbose 2>&1 || echo "not-available"
  echo
  echo "## CUDA"
  nvcc --version 2>&1 || echo "not-available"
  echo
  echo "## TensorRT"
  dpkg-query -W 'libnvinfer*' 2>/dev/null || \
    python3 -c 'import tensorrt as trt; print(trt.__version__)' 2>/dev/null || \
    echo "not-available"
  echo
  echo "## storage"
  df -hT "$ROOT" 2>/dev/null || true
  echo
  echo "## memory"
  free -h 2>/dev/null || true
} > "$OUT"

echo "M9_PLATFORM_MANIFEST=$OUT"
