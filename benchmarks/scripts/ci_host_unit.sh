#!/usr/bin/env bash
# Host-unit checks for GitHub Actions / Docker cpu-ci (no GPU required).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "== compileall =="
python3 -m compileall -q python scripts plugins export/insert_plugin_node.py

echo "== ruff (selected) =="
if command -v ruff >/dev/null 2>&1; then
  # Syntax / undefined-name class only; full style lint is tracked separately.
  ruff check python/occudeploy scripts/m6_compose_profile.py \
    --select E9,F63,F7,F82 --ignore E501
fi

echo "== gen_golden =="
python3 python/occudeploy/gen_golden.py \
  --config configs/bevpool_small.json \
  --out tests/golden

test -f tests/golden/bevpool_small/meta.txt
test -f tests/golden/bevpool_small/depth_fp32.bin
test -f tests/golden/bevpool_small/out_ref_fp32.bin

echo "== M9 host tests =="
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q \
  tests/test_m9_platform.py \
  tests/test_m9_tegrastats_parser.py

echo "== evidence summaries present =="
for f in \
  evidence/M3/B6_REAL_GEOMETRY.md \
  evidence/M5/M5_SUMMARY.md \
  evidence/M6/M6_SUMMARY.md \
  evidence/M6/M6_INT8_FINAL.json \
  evidence/M7/M7_SUMMARY.md \
  evidence/M9/M9_SUMMARY.md
do
  test -f "$f" || { echo "missing $f"; exit 1; }
done

echo "CI_HOST_UNIT_PASS"
