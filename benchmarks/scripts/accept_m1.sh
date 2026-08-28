#!/usr/bin/env bash
# M1 一键验收：golden 生成 → 构建 → 正确性 → benchmark → evidence 落盘
set -euo pipefail
cd "$(dirname "$0")/../.."

PY=${OCCUDEPLOY_PYTHON:-python3}
STAMP=$(date +%Y%m%d_%H%M%S)
EV=evidence/M1
mkdir -p "$EV" benchmarks/raw

echo "== [1/5] golden =="
$PY python/occudeploy/gen_golden.py --config configs/bevpool_small.json --out tests/golden ${OCCUDEPLOY_SKIP_TORCH:+--skip-torch-check} | tee "$EV/golden_$STAMP.log"
$PY python/occudeploy/gen_golden.py --config configs/bevpool_nusc_like.json --out tests/golden ${OCCUDEPLOY_SKIP_TORCH:+--skip-torch-check} | tee -a "$EV/golden_$STAMP.log"

echo "== [2/5] build =="
cmake --preset x86-release >/dev/null
cmake --build --preset x86-release -j >/dev/null

echo "== [3/5] ctest =="
ctest --preset x86-release --output-on-failure | tee "$EV/ctest_$STAMP.log"

echo "== [4/5] benchmark =="
BJSON=benchmarks/raw/bevpool_nusc_like_$STAMP.json
./build/x86-release/plugins/voxel_pool_v3/bevpool_test \
  --golden tests/golden/bevpool_nusc_like --bench --warmup 200 --iters 1000 \
  --json "$BJSON" | tee "$EV/bench_$STAMP.log"
cp "$BJSON" "$EV/"

echo "== [5/5] evidence hash =="
MANIFEST="$EV/manifest_$STAMP.txt"
{
  echo "# M1 evidence manifest ($STAMP)"
  echo "git_commit: $(git rev-parse HEAD 2>/dev/null || echo 'not-a-repo-yet')"
  nvidia-smi --query-gpu=name,driver_version,clocks.sm,power.limit --format=csv,noheader
  # 不哈希 manifest 自身（写入中哈希不可复验）
  find "$EV" -name "*$STAMP*" ! -name "manifest_$STAMP.txt" -print0 | xargs -0 sha256sum
  sha256sum tests/golden/*/manifest.json
} > "$MANIFEST"
cat "$MANIFEST"

echo "M1 acceptance complete -> $EV"
