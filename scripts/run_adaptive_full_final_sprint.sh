#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/cirfeat}"
FULL_ROOT="${FULL_ROOT:-outputs/vast_full_calibrated_v2_20260728}"
ADAPTIVE_ROOT="${ADAPTIVE_ROOT:-outputs/vast_adaptive_calibration_20260728}"
RUN_ROOT="${RUN_ROOT:-outputs/vast_adaptive_full_sprint_20260728}"
NUM_SHARDS="${NUM_SHARDS:-8}"
INFERENCE_BATCH_SIZE="${INFERENCE_BATCH_SIZE:-8}"
CPU_THREADS="${CPU_THREADS:-2}"

cd "$PROJECT_ROOT"
source /venv/main/bin/activate
export OMP_NUM_THREADS="$CPU_THREADS"
export OPENBLAS_NUM_THREADS="$CPU_THREADS"
export MKL_NUM_THREADS="$CPU_THREADS"
export NUMEXPR_NUM_THREADS="$CPU_THREADS"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

checkpoint="$ADAPTIVE_ROOT/training/best.pt"
baseline="$FULL_ROOT/baseline/xfeat_full.csv"
test -s "$checkpoint"
test -s "$baseline"
mkdir -p "$RUN_ROOT"/{evaluation,analysis}
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$RUN_ROOT/started_utc.txt"

pids=()
for shard in $(seq 0 $((NUM_SHARDS - 1))); do
  output="$RUN_ROOT/evaluation/shard${shard}"
  mkdir -p "$output"
  python scripts/run_evaluation.py \
    --methods xfeat \
    --profile full \
    --device cuda \
    --seed 0 \
    --checkpoint "$checkpoint" \
    --top-k 1024 \
    --inference-batch-size "$INFERENCE_BATCH_SIZE" \
    --num-shards "$NUM_SHARDS" \
    --shard-index "$shard" \
    --cpu-threads "$CPU_THREADS" \
    --output-root "$output" &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
if [[ "$failed" -ne 0 ]]; then
  echo "Adaptive full-profile sprint shard failed" >&2
  exit 3
fi

python scripts/merge_evaluation_shards.py \
  --inputs "$RUN_ROOT/evaluation"/shard*/cirfeat_frequency_gated_adaptive_full.csv \
  --output "$RUN_ROOT/evaluation/cirfeat_frequency_gated_adaptive_full.csv"

python - "$baseline" "$RUN_ROOT" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd

baseline_path = Path(sys.argv[1])
root = Path(sys.argv[2])
candidate_path = root / "evaluation/cirfeat_frequency_gated_adaptive_full.csv"
baseline = pd.read_csv(baseline_path)
candidate = pd.read_csv(candidate_path)
keys = ["sequence", "sequence_type", "target_index", "corruption", "severity"]
if len(candidate) != 44080:
    raise SystemExit(f"expected 44080 rows, got {len(candidate)}")
if not baseline[keys].astype(str).equals(candidate[keys].astype(str)):
    raise SystemExit("adaptive full-profile pairing keys differ")
if not (baseline["seed"].to_numpy() == candidate["seed"].to_numpy()).all():
    raise SystemExit("adaptive full-profile corruption seeds differ")
(root / "analysis/validation.json").write_text(
    json.dumps(
        {
            "status": "PASS",
            "profile": "full",
            "rows": len(candidate),
            "conditions": 76,
            "paired": True,
            "num_shards": 8,
        },
        indent=2,
    )
)
PY

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$RUN_ROOT/completed_utc.txt"
find "$RUN_ROOT" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum > "$RUN_ROOT/SHA256SUMS"
tar -czf "${RUN_ROOT}.tar.gz" "$RUN_ROOT"
sha256sum "${RUN_ROOT}.tar.gz" > "${RUN_ROOT}.tar.gz.sha256"
echo "PASS: adaptive full-profile final sprint completed"
