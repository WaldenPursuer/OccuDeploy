#!/usr/bin/env bash
# M8 acceptance: public-repo hygiene + host CI unit (no GPU).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/evidence/M8/accept_${STAMP}"
mkdir -p "$OUT"

fail() { echo "FAIL: $*" | tee -a "$OUT/gates.log"; exit 1; }
pass() { echo "PASS: $*" | tee -a "$OUT/gates.log"; }

: > "$OUT/gates.log"

for f in LICENSE NOTICE README.md docs/operators.md docs/upstream/bevdet_camonly_occupancy.md \
         Dockerfile .github/workflows/ci.yml scripts/fetch_third_party.sh \
         benchmarks/scripts/ci_host_unit.sh; do
  [[ -f "$f" ]] || fail "missing $f"
done
pass "required M8 files present"

# Must not stage secrets / datasets / engines / evaluation records if git exists
if [[ -d .git ]]; then
  if git ls-files --error-unmatch data >/dev/null 2>&1; then
    fail "data/ is tracked"
  fi
  if git ls-files evidence 2>/dev/null | grep -q .; then
    fail "evidence/ is tracked"
  fi
  if git ls-files '*.engine' 2>/dev/null | grep -q .; then
    fail "engine files are tracked"
  fi
  pass "git hygiene: data/evidence/engines not tracked"
else
  pass "git not initialized yet (skip track checks)"
fi

bash benchmarks/scripts/ci_host_unit.sh | tee "$OUT/ci_host_unit.log"
pass "ci_host_unit"

{
  echo "# M8 acceptance manifest"
  echo "timestamp: $STAMP"
  echo "host_unit: pass"
  sha256sum LICENSE NOTICE README.md docs/operators.md \
    .github/workflows/ci.yml Dockerfile \
    docs/upstream/bevdet_camonly_occupancy.md 2>/dev/null || true
} | tee "$OUT/manifest.txt"

echo "M8_ACCEPT_PASS out=$OUT"
