#!/usr/bin/env bash
# 幂等解压 M3 外部资产。默认跳过 29 GB trainval 图像，需显式传参启用。
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DOWNLOADS=${M3_DOWNLOADS_DIR:-"$ROOT/data/downloads"}
DATA=${M3_DATA_DIR:-"$ROOT/data"}
INCLUDE_TRAINVAL_IMAGES=0
CHECK_ONLY=0

usage() {
  cat <<'EOF'
Usage: scripts/m3_extract_assets.sh [--check] [--include-trainval-images]

  --check                    只核查输入包和现有目录，不解压
  --include-trainval-images  解压约 29 GB 的 Occ3D trainval imgs.tar.gz

可用 M3_DOWNLOADS_DIR、M3_DATA_DIR 覆盖默认路径。
EOF
}

while (($#)); do
  case "$1" in
    --check) CHECK_ONLY=1 ;;
    --include-trainval-images) INCLUDE_TRAINVAL_IMAGES=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

required=(
  "$DOWNLOADS/v1.0-mini.tgz"
  "$DOWNLOADS/v1.0-trainval_meta.tgz"
  "$DOWNLOADS/Occupancy3D-nuScenes-mini/annotations.json"
  "$DOWNLOADS/Occupancy3D-nuScenes-mini/gts.tar.gz"
  "$DOWNLOADS/Occupancy3D-nuScenes-mini/imgs.tar.gz"
  "$DOWNLOADS/CVPR23-Occupancy/annotations.json"
  "$DOWNLOADS/CVPR23-Occupancy/gts.tar.gz"
)
if ((INCLUDE_TRAINVAL_IMAGES)); then
  required+=("$DOWNLOADS/CVPR23-Occupancy/imgs.tar.gz")
fi

missing=0
for path in "${required[@]}"; do
  if [[ -f "$path" ]]; then
    printf 'OK      %s\n' "$path"
  else
    printf 'MISSING %s\n' "$path" >&2
    missing=1
  fi
done
((missing == 0)) || exit 1

if ((CHECK_ONLY)); then
  for path in \
    "$DATA/nuscenes/v1.0-mini" \
    "$DATA/nuscenes/v1.0-trainval" \
    "$DATA/occ3d/mini/gts" \
    "$DATA/occ3d/trainval/gts" \
    "$DATA/occ3d/trainval/imgs"; do
    [[ -e "$path" ]] && printf 'PRESENT %s\n' "$path" || printf 'ABSENT  %s\n' "$path"
  done
  echo "check-only: no archive was extracted"
  exit 0
fi

mkdir -p "$DATA/nuscenes" "$DATA/occ3d/mini" "$DATA/occ3d/trainval" \
  "$DATA/checkpoints/bevdet_occ"

safe_extract() {
  local archive=$1
  local destination=$2
  local sentinel=$3
  if [[ -e "$sentinel" ]]; then
    printf 'SKIP    %s (sentinel: %s)\n' "$archive" "$sentinel"
    return
  fi
  printf 'EXTRACT %s -> %s\n' "$archive" "$destination"
  python3 - "$archive" "$destination" <<'PY'
import os
import sys
import tarfile
from pathlib import Path

archive = Path(sys.argv[1])
destination = Path(sys.argv[2])
destination.mkdir(parents=True, exist_ok=True)
base = destination.resolve()

with tarfile.open(archive, "r:*") as tf:
    members = tf.getmembers()
    for member in members:
        target = (base / member.name).resolve()
        if target != base and base not in target.parents:
            raise RuntimeError(f"unsafe archive path: {member.name}")
        if member.issym() or member.islnk():
            link_target = (target.parent / member.linkname).resolve()
            if link_target != base and base not in link_target.parents:
                raise RuntimeError(
                    f"unsafe archive link: {member.name} -> {member.linkname}"
                )
    tf.extractall(base, members=members)
PY
  [[ -e "$sentinel" ]] || {
    echo "archive extracted but sentinel is missing: $sentinel" >&2
    exit 1
  }
}

safe_extract "$DOWNLOADS/v1.0-mini.tgz" "$DATA/nuscenes" \
  "$DATA/nuscenes/v1.0-mini"
if [[ -d "$DATA/nuscenes/samples" && ! -e "$DATA/nuscenes/samples_native_mini" ]]; then
  mv "$DATA/nuscenes/samples" "$DATA/nuscenes/samples_native_mini"
fi

safe_extract "$DOWNLOADS/v1.0-trainval_meta.tgz" "$DATA/nuscenes" \
  "$DATA/nuscenes/v1.0-trainval"

install -m 0644 "$DOWNLOADS/Occupancy3D-nuScenes-mini/annotations.json" \
  "$DATA/occ3d/mini/annotations.json"
safe_extract "$DOWNLOADS/Occupancy3D-nuScenes-mini/gts.tar.gz" \
  "$DATA/occ3d/mini" "$DATA/occ3d/mini/gts"
safe_extract "$DOWNLOADS/Occupancy3D-nuScenes-mini/imgs.tar.gz" \
  "$DATA/occ3d/mini" "$DATA/occ3d/mini/imgs"

install -m 0644 "$DOWNLOADS/CVPR23-Occupancy/annotations.json" \
  "$DATA/occ3d/trainval/annotations.json"
safe_extract "$DOWNLOADS/CVPR23-Occupancy/gts.tar.gz" \
  "$DATA/occ3d/trainval" "$DATA/occ3d/trainval/gts"
if ((INCLUDE_TRAINVAL_IMAGES)); then
  safe_extract "$DOWNLOADS/CVPR23-Occupancy/imgs.tar.gz" \
    "$DATA/occ3d/trainval" "$DATA/occ3d/trainval/imgs"
else
  echo "SKIP    trainval imgs.tar.gz (pass --include-trainval-images to extract)"
fi

ensure_link() {
  local target=$1
  local link=$2
  if [[ -L "$link" ]]; then
    ln -sfn "$target" "$link"
  elif [[ -e "$link" ]]; then
    echo "refusing to replace non-symlink: $link" >&2
    exit 1
  else
    ln -s "$target" "$link"
  fi
}

ensure_link "../occ3d/trainval/gts" "$DATA/nuscenes/gts"
mkdir -p "$DATA/nuscenes/samples"
camera_source="../../occ3d/mini/imgs"
if [[ -d "$DATA/occ3d/trainval/imgs/CAM_FRONT" ]]; then
  camera_source="../../occ3d/trainval/imgs"
fi
for camera in CAM_BACK CAM_BACK_LEFT CAM_BACK_RIGHT CAM_FRONT CAM_FRONT_LEFT CAM_FRONT_RIGHT; do
  ensure_link "$camera_source/$camera" "$DATA/nuscenes/samples/$camera"
done
for sensor in LIDAR_TOP RADAR_BACK_LEFT RADAR_BACK_RIGHT RADAR_FRONT RADAR_FRONT_LEFT RADAR_FRONT_RIGHT; do
  ensure_link "../samples_native_mini/$sensor" "$DATA/nuscenes/samples/$sensor"
done

ckpt_dir="$DOWNLOADS/bevdet-dev2.1"
for ckpt in \
  bevdet-occ-r50-4d-stereo_384704-24e.pth \
  bevdet-r50-4d-stereo-cbgs.pth; do
  if [[ -f "$ckpt_dir/$ckpt" ]]; then
    ensure_link "../../downloads/bevdet-dev2.1/$ckpt" \
      "$DATA/checkpoints/bevdet_occ/$ckpt"
  fi
done

echo "M3 asset extraction/layout complete"
