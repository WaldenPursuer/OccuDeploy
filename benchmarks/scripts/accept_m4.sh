#!/usr/bin/env bash
# M4 验收。默认 quick：只做 ONNX checker 与已有 engine 反序列化。
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"

MODE=quick
case "${1:-}" in
  "") ;;
  --quick) MODE=quick ;;
  --full) MODE=full ;;
  -h|--help)
    echo "Usage: benchmarks/scripts/accept_m4.sh [--quick|--full]"
    echo "  --quick (default): checker + deserialize smoke; reuse existing expensive evidence"
    echo "  --full: additionally rerun bevdet PT-ORT and occudeploy align/build"
    exit 0
    ;;
  *) echo "unknown argument: $1" >&2; exit 2 ;;
esac

CONDA_BIN=${CONDA_EXE:-}
if [[ -z "$CONDA_BIN" ]]; then
  for candidate in "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda"; do
    if [[ -x "$candidate" ]]; then
      CONDA_BIN=$candidate
      break
    fi
  done
fi
if [[ -z "$CONDA_BIN" ]] && command -v conda >/dev/null 2>&1; then
  CONDA_BIN=$(command -v conda)
fi
: "${CONDA_BIN:?conda not found; set CONDA_EXE=/path/to/conda}"

STAMP=$(date +%Y%m%d_%H%M%S)
AUDIT="$ROOT/evidence/M4/audit/$STAMP"
ARTIFACTS="$ROOT/export/artifacts"
ENGINES="$ROOT/export/engines"
PLUGIN="$ROOT/build/x86-release/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so"
mkdir -p "$AUDIT"

write_manifest() {
  local rc=$1
  local manifest="$AUDIT/manifest.txt"
  trap - EXIT
  {
    echo "# M4 audit manifest"
    echo "timestamp: $STAMP"
    echo "mode: $MODE"
    echo "exit_code: $rc"
    echo "git_commit: $(git rev-parse HEAD 2>/dev/null || echo not-a-git-repository)"
    echo "engine_note: TensorRT engines are gitignored and must be rebuilt locally"
    echo
    echo "# SHA256"
    for file in "$AUDIT"/*; do
      [[ -f "$file" && "$file" != "$manifest" ]] && sha256sum "$file"
    done
  } > "$manifest"
  printf 'M4 %s audit exit=%s -> %s\n' "$MODE" "$rc" "$AUDIT"
  exit "$rc"
}
trap 'write_manifest $?' EXIT

if [[ "$MODE" == full ]]; then
  echo "== [1/4] PyTorch ↔ ORT (bevdet env) =="
  "$CONDA_BIN" run --no-capture-output -n bevdet \
    python "$ROOT/scripts/m4_pt_ort_align.py" \
      --out "$AUDIT/pt_ort_align.json" \
      2>&1 | tee "$AUDIT/pt_ort_align.log"

  echo "== [2/4] ORT ↔ TRT align/build (occudeploy env) =="
  "$CONDA_BIN" run --no-capture-output -n occudeploy \
    python "$ROOT/scripts/m4_align_and_build_engines.py" \
      --artifacts "$ARTIFACTS" \
      --engines "$ENGINES" \
      --evidence "$AUDIT/align_build" \
      2>&1 | tee "$AUDIT/align_build.log"
else
  echo "== quick mode: reuse expensive PT-ORT and align/build evidence =="
  printf 'pt_ort_align=%s\nsegment_align_engines=%s\n' \
    "$([[ -f evidence/M4/pt_ort_align.json ]] && echo present || echo missing)" \
    "$([[ -f evidence/M4/segment_align_engines.json ]] && echo present || echo missing)" \
    | tee "$AUDIT/reused_evidence.txt"
fi

echo "== ONNX checker =="
"$CONDA_BIN" run --no-capture-output -n occudeploy \
  python - "$ARTIFACTS" "$AUDIT/onnx_checker.json" <<'PY' \
  | tee "$AUDIT/onnx_checker.log"
import json
import sys
from pathlib import Path

import onnx

root = Path(sys.argv[1])
out = Path(sys.argv[2])
rows = []
for path in sorted(root.glob("*.onnx")):
    row = {"path": str(path), "bytes": path.stat().st_size}
    try:
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
        row["pass"] = True
    except Exception as exc:
        row.update(pass_=False, error=str(exc))
        row["pass"] = row.pop("pass_")
    rows.append(row)
report = {
    "artifacts": rows,
    "count": len(rows),
    "all_pass": bool(rows) and all(row["pass"] for row in rows),
}
out.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
if not report["all_pass"]:
    raise SystemExit(1)
PY

echo "== TensorRT deserialize smoke =="
"$CONDA_BIN" run --no-capture-output -n occudeploy \
  python - "$ENGINES" "$PLUGIN" "$AUDIT/deserialize_smoke.json" <<'PY' \
  | tee "$AUDIT/deserialize_smoke.log"
import ctypes
import json
import sys
from pathlib import Path

import tensorrt as trt

engine_dir = Path(sys.argv[1])
plugin = Path(sys.argv[2])
out = Path(sys.argv[3])
plugin_loaded = False
plugin_error = None
if plugin.is_file():
    try:
        ctypes.CDLL(str(plugin), mode=ctypes.RTLD_GLOBAL)
        plugin_loaded = True
    except Exception as exc:
        plugin_error = str(exc)

logger = trt.Logger(trt.Logger.WARNING)
runtime = trt.Runtime(logger)
rows = []
for path in sorted(engine_dir.glob("*.engine")):
    row = {"path": str(path), "bytes": path.stat().st_size}
    try:
        engine = runtime.deserialize_cuda_engine(path.read_bytes())
        if engine is None:
            raise RuntimeError("deserialize_cuda_engine returned None")
        row["io_tensors"] = [
            engine.get_tensor_name(i) for i in range(engine.num_io_tensors)
        ]
        row["pass"] = True
    except Exception as exc:
        row.update(pass_=False, error=str(exc))
        row["pass"] = row.pop("pass_")
    rows.append(row)
report = {
    "tensorrt": trt.__version__,
    "plugin_loaded": plugin_loaded,
    "plugin_error": plugin_error,
    "engines": rows,
    "count": len(rows),
    "all_pass": bool(rows) and all(row["pass"] for row in rows),
}
out.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
if not report["all_pass"]:
    raise SystemExit(1)
PY

"$CONDA_BIN" run --no-capture-output -n occudeploy \
  python - "$AUDIT" "$MODE" <<'PY'
import json
import sys
from pathlib import Path

audit = Path(sys.argv[1])
mode = sys.argv[2]
checker = json.loads((audit / "onnx_checker.json").read_text())
deserialize = json.loads((audit / "deserialize_smoke.json").read_text())
summary = {
    "mode": mode,
    "onnx_checker_pass": checker["all_pass"],
    "onnx_count": checker["count"],
    "deserialize_pass": deserialize["all_pass"],
    "engine_count": deserialize["count"],
    "soft_gate": (
        "M4 ORT-vs-TRT remains a soft gate; use real activations before "
        "tightening numerical tolerance."
    ),
}
(audit / "summary.json").write_text(json.dumps(summary, indent=2))
PY
