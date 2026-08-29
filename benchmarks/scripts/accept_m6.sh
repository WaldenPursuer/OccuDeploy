#!/usr/bin/env bash
# M6 production-selective Q/DQ acceptance: dev256 gate then full6019.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
MODE=${1:---quick}
if [[ "$MODE" != --quick && "$MODE" != --full ]]; then
  echo "Usage: $0 [--quick|--full]" >&2
  exit 2
fi
STAMP=$(date +%Y%m%d_%H%M%S)
EV="$ROOT/evidence/M6/accept_rework_$STAMP"
mkdir -p "$EV"
CONDA_BIN=${CONDA_EXE:-"$HOME/miniconda3/bin/conda"}
CALIB="$ROOT/export/m6_calib/train_stratified64/manifest.json"
VAL_ACT="$ROOT/export/m6_calib/val_holdout8/manifest.json"
DEV="$ROOT/export/m6_compact/val_dev256"
FULL="$ROOT/export/m6_compact/val_full6019"
QROOT="$ROOT/export/m6_quant_rework"
EROOT="$ROOT/export/engines_rework"

finish() {
  rc=$?
  trap - EXIT
  {
    echo "# M6 INT8 rework acceptance"
    echo "timestamp: $STAMP"
    echo "mode: $MODE"
    echo "exit_code: $rc"
    echo "calibration: train/scene-stratified/64"
    echo "development: val/scene-stratified/256"
    echo "final_validation: val/sequential/6019"
    echo
    for file in "$EV"/*; do
      [[ -f "$file" && "$file" != "$EV/manifest.txt" ]] &&
        sha256sum "$file"
    done
  } > "$EV/manifest.txt"
  echo "M6 rework acceptance exit=$rc -> $EV"
  exit "$rc"
}
trap finish EXIT

python -m py_compile \
  scripts/m6_collect_calib.py \
  scripts/m6_build_quant_engines.py \
  scripts/m6_validate_qdq.py \
  scripts/m6_export_compact_inputs.py \
  scripts/m6_eval_precision.py \
  scripts/m6_compose_profile.py \
  scripts/m6_run_pareto.py \
  scripts/m6_summarize_calibration.py \
  scripts/m6_qat_decision.py \
  scripts/m6_closeout.py
cmake --build --preset x86-release --target occu_infer_e2e -j 4 \
  2>&1 | tee "$EV/cmake_build.log"

if [[ "$MODE" == --full ]]; then
  "$CONDA_BIN" run --no-capture-output -n bevdet \
    python scripts/m6_collect_calib.py --split train \
      --ann data/nuscenes/bevdetv2-nuscenes_infos_train.pkl \
      --num 64 --sampling scene-stratified --seed 20260805 \
      --storage-dtype f16 \
      --out "$ROOT/export/m6_calib/train_stratified64" \
    2>&1 | tee "$EV/calibration.log"
  "$CONDA_BIN" run --no-capture-output -n bevdet \
    python scripts/m6_collect_calib.py --split val \
      --ann data/nuscenes/bevdetv2-nuscenes_infos_val.pkl \
      --num 8 --sampling scene-stratified --seed 20260806 \
      --storage-dtype f16 --out "$ROOT/export/m6_calib/val_holdout8" \
    2>&1 | tee "$EV/validation_activations.log"

  "$CONDA_BIN" run --no-capture-output -n occudeploy \
    python scripts/m6_build_quant_engines.py --variants fp16 \
      --calib-manifest "$CALIB" --calib-samples 64 \
      --quant-root "$QROOT" --engines-root "$EROOT" --iterations 30 \
    2>&1 | tee "$EV/fp16_build.log"
  for n in 8 16 32 64; do
    "$CONDA_BIN" run --no-capture-output -n occudeploy \
      python scripts/m6_build_quant_engines.py --variants minmax \
        --segments main_encoder stereo_ref --calib-manifest "$CALIB" \
        --calib-samples "$n" --quant-root "$QROOT" \
        --engines-root "$EROOT" \
        --nodes-config quantization/m6_profiles.json \
        --profile-name main_ref --iterations 30 \
        --evidence "$ROOT/evidence/M6/calibration_ablation_n${n}.json" \
      2>&1 | tee "$EV/calibration_n${n}.log"
  done
  python scripts/m6_summarize_calibration.py \
    --manifest "$CALIB" \
    --report-pattern "$ROOT/evidence/M6/calibration_ablation_n{n}.json" \
    --output "$ROOT/evidence/M6/calibration_ablation.json" \
    2>&1 | tee "$EV/calibration_summary.log"
  "$CONDA_BIN" run --no-capture-output -n occudeploy \
    python scripts/m6_validate_qdq.py --manifest "$VAL_ACT" \
      --variant int8_minmax_n64 --samples 4 \
      --segments main_encoder stereo_ref --quant-root "$QROOT" \
      --engines-root "$EROOT" \
      --out "$ROOT/evidence/M6/qdq_diagnostics_n64.json" \
    2>&1 | tee "$EV/qdq_diagnostics.log"

  for profile in depthnet_rollback preprocess_rollback bev_encoder_rollback; do
    case "$profile" in
      depthnet_rollback) segment=depthnet ;;
      preprocess_rollback) segment=preprocess ;;
      bev_encoder_rollback) segment=bev_occ ;;
    esac
    "$CONDA_BIN" run --no-capture-output -n occudeploy \
      python scripts/m6_build_quant_engines.py --variants minmax \
        --segments "$segment" --calib-manifest "$CALIB" \
        --calib-samples 64 --quant-root "$QROOT" --engines-root "$EROOT" \
        --nodes-config quantization/m6_profiles.json \
        --profile-name "$profile" --variant-tag "$profile" --iterations 30 \
        --evidence "$ROOT/evidence/M6/${profile}_build.json" \
      2>&1 | tee "$EV/${profile}.log"
  done

  "$CONDA_BIN" run --no-capture-output -n bevdet \
    python scripts/m6_export_compact_inputs.py --num 256 \
      --sampling scene-stratified --seed 20260805 --out "$DEV" \
    2>&1 | tee "$EV/dev256_export.log"
  "$CONDA_BIN" run --no-capture-output -n bevdet \
    python scripts/m6_export_compact_inputs.py --num 0 \
      --sampling sequential --out "$FULL" \
    2>&1 | tee "$EV/full6019_export.log"
fi

test -f "$CALIB"
test -f "$VAL_ACT"
test -f "$DEV/manifest.json"
test -f "$FULL/manifest.json"

if [[ "$MODE" == --full ]]; then
  "$CONDA_BIN" run --no-capture-output -n occudeploy \
    python scripts/m6_compose_profile.py --int8-name int8_minmax_n64 \
      --profile-name main_ref \
      --evidence "$ROOT/evidence/M6/profile_main_ref.json"
  "$CONDA_BIN" run --no-capture-output -n occudeploy \
    python scripts/m6_compose_profile.py --int8-name int8_minmax_n64 \
      --profile-name main_ref_depthnet \
      --segment-source depthnet=int8_minmax_n64_depthnet_rollback \
      --evidence "$ROOT/evidence/M6/profile_main_ref_depthnet.json"
  "$CONDA_BIN" run --no-capture-output -n occudeploy \
    python scripts/m6_compose_profile.py --int8-name int8_minmax_n64 \
      --profile-name main_ref_preprocess \
      --segment-source preprocess=int8_minmax_n64_preprocess_rollback \
      --evidence "$ROOT/evidence/M6/profile_main_ref_preprocess.json"
  "$CONDA_BIN" run --no-capture-output -n occudeploy \
    python scripts/m6_compose_profile.py --int8-name int8_minmax_n64 \
      --profile-name main_ref_bev_encoder \
      --segment-source bev_occ=int8_minmax_n64_bev_encoder_rollback \
      --evidence "$ROOT/evidence/M6/profile_main_ref_bev_encoder.json"

  DEV_EV="$ROOT/evidence/M6/dev256"
  "$CONDA_BIN" run --no-capture-output -n occudeploy \
    python scripts/m6_run_pareto.py --dump-dir "$DEV" \
      --manifest "$DEV/manifest.json" --frames 256 --start-frame 0 \
      --iterations 100 --evidence "$DEV_EV" \
      --profile fp16="$EROOT/fp16" \
      --profile main_ref="$EROOT/main_ref" \
      --profile main_ref_depthnet="$EROOT/main_ref_depthnet" \
      --profile main_ref_preprocess="$EROOT/main_ref_preprocess" \
      --profile main_ref_bev_encoder="$EROOT/main_ref_bev_encoder" \
    2>&1 | tee "$EV/dev256_pareto.log"
  python scripts/m6_qat_decision.py \
    --pareto "$DEV_EV/pareto_rework.json" \
    --output "$ROOT/evidence/M6/qat_decision.json" \
    2>&1 | tee "$EV/qat_decision.log"
  WINNER=$(python -c \
    'import json; print(json.load(open("evidence/M6/dev256/pareto_rework.json"))["winner"] or "")')
  test -n "$WINNER"
  FULL_EV="$ROOT/evidence/M6/full6019"
  "$CONDA_BIN" run --no-capture-output -n occudeploy \
    python scripts/m6_run_pareto.py --dump-dir "$FULL" \
      --manifest "$FULL/manifest.json" --frames 6019 --start-frame 0 \
      --iterations 100 --evidence "$FULL_EV" \
      --profile fp16="$EROOT/fp16" \
      --profile "$WINNER=$EROOT/$WINNER" \
    2>&1 | tee "$EV/full6019.log"
  if [[ -z "${M3_MIOU:-}" ]]; then
    echo "FAIL: set M3_MIOU from local evidence/M3 (not stored in the public repo)" | tee -a "$EV/gates.log"
    exit 1
  fi
  python scripts/m6_closeout.py \
    --dev-pareto "$DEV_EV/pareto_rework.json" \
    --fp16-precision "$FULL_EV/precision/fp16.json" \
    --fp16-runtime "$FULL_EV/runtime/fp16.json" \
    --int8-precision "$FULL_EV/precision/$WINNER.json" \
    --int8-runtime "$FULL_EV/runtime/$WINNER.json" \
    --m3-miou "$M3_MIOU" \
    --output "$ROOT/evidence/M6/M6_INT8_FINAL.json" \
    2>&1 | tee "$EV/closeout.log"
fi

python - <<'PY' | tee "$EV/gates.log"
import json
from pathlib import Path
root = Path("evidence/M6")
calib = json.loads((root / "calibration_ablation.json").read_text())
diag = json.loads((root / "qdq_diagnostics_n64.json").read_text())
dev = json.loads((root / "dev256/pareto_rework.json").read_text())
qat = json.loads((root / "qat_decision.json").read_text())
final = json.loads((root / "M6_INT8_FINAL.json").read_text())
assert calib["pass"] and calib["sample_count"] == 64
assert diag["pass"]
assert dev["winner"] and dev["production_int8_available"]
assert qat["pass"]
assert final["production_int8_pass"]
assert final["validation_samples"] == 6019
print("M6_INT8_REWORK_GATES_PASS")
print(json.dumps({
    "winner": final["winner"],
    "miou_drop": final["fp16_to_int8_miou_drop"],
    "latency_gain_percent": final["latency_gain_percent"],
    "memory_gain_percent": final["device_memory_gain_percent"],
}, indent=2))
PY

echo "M6_INT8_REWORK_ACCEPT_PASS"
