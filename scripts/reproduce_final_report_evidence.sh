#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$HOME/.venv/bin/python}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${1:-$ROOT/report-refinement/targeted-remediation-v2/evidence/replay-$STAMP}"
BASE="$ROOT/results_v2/revision_20261025/report_completion_20261028/retry_locked_bundle/binary_run"
ARCHIVE="$ROOT/results_v2/revision_20261025/sources/hagrid-sample-120k-384p.zip"

if [[ ! -x "$PYTHON_BIN" ]]; then
  printf 'Python executable is missing: %s\n' "$PYTHON_BIN" >&2
  exit 2
fi
mkdir -p "$OUT_DIR"
cd "$ROOT"

printf '%s  %s\n' \
  '4abf80c961c45adfad400d3ca52a4ad0f097d0fc80106ac67875ae118f58bed5' \
  "${ARCHIVE#$ROOT/}" | sha256sum --check --status -
printf '%s  %s\n' \
  'fdd5bf3d422c0fadf973cf5450bda649bdd243a647e800b62a62cc8c4a90dadf' \
  'results_v2/revision_20261025/source_data/metadata/manifest.csv' \
  '85a5073b86e6c92898162abea5c5fc9d9adead1bf53711c04dd1ce3639d7a75c' \
  'results_v2/revision_20261025/derived_data/metadata/manifest.csv' \
  'd53363b8fb2a990bc3952273c6023b706ce4b25fc9c287f2289bcfa2acf4d83b' \
  'results_v2/revision_20261025/derived_data/metadata/rejections.csv' | sha256sum --check --status -

"$PYTHON_BIN" scripts/recalculate_saved_source_metrics.py --base "$BASE" --output-dir "$OUT_DIR"
"$PYTHON_BIN" scripts/audit_manifest_contingency.py --output-dir "$OUT_DIR"
"$PYTHON_BIN" scripts/analyze_gap_candidates.py --base "$BASE" --output-dir "$OUT_DIR"
"$PYTHON_BIN" scripts/verify_saved_checkpoints.py --base "$BASE" --output "$OUT_DIR/checkpoint_load_verification.json"
"$PYTHON_BIN" -m pytest -q \
  tests/test_report_evidence_tools.py \
  tests/test_v2_data.py \
  tests/test_v2_live.py \
  tests/test_webcam_runtime.py

"$PYTHON_BIN" - "$OUT_DIR" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1])
result={'status':'PASS','mode':'saved-evidence verification',
        'new_training_run':False,'camera_opened':False,
        'outputs':['source_metrics_by_seed.csv','source_metrics_summary.csv',
                   'manifest_contingency.csv','manifest_contingency.json',
                   'gap_validation_summary.csv','gap_learning_curves.csv',
                   'gap_analysis.json','checkpoint_load_verification.json'],
        'note':'This reproduces saved evidence and validates checkpoint loading; it is not a full training reproduction or webcam benchmark.'}
(out/'reproduction_run.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2))
PY

printf 'Saved-evidence checks completed in %s\n' "$OUT_DIR"
