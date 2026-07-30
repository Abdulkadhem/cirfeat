#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/cirfeat}"
EXTRA_ROOT="${EXTRA_ROOT:-outputs/vast_extra_seeds_20260728}"
RUN_ROOT="${RUN_ROOT:-outputs/vast_adaptive_calibration_20260728}"
SOURCE="${SOURCE:-outputs/vast_scale_calibration_20260727/checkpoints/alpha_025_seed0.pt}"
NUM_SHARDS="${NUM_SHARDS:-2}"

cd "$PROJECT_ROOT"
source /venv/main/bin/activate
test -f "$EXTRA_ROOT/analysis/validation.json"
grep -q '"status": "PASS"' "$EXTRA_ROOT/analysis/validation.json"
mkdir -p "$RUN_ROOT"/{training,evaluation,analysis}
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$RUN_ROOT/started_utc.txt"

if [[ -s "$RUN_ROOT/training/best.pt" ]]; then
  echo "KEEP completed adaptive pretraining: $RUN_ROOT/training/best.pt"
else
  python scripts/train_adaptive_calibrator.py \
    --source "$SOURCE" \
    --data-root data/coco/val2017 \
    --output-dir "$RUN_ROOT/training" \
    --device cuda \
    --seed 5 \
    --max-steps 800 \
    --batch-size 32 \
    --workers 8 \
    --validation-batches 8
fi

pids=()
for shard in $(seq 0 $((NUM_SHARDS - 1))); do
  output="$RUN_ROOT/evaluation/shard${shard}"
  mkdir -p "$output"
  result="$output/cirfeat_frequency_gated_adaptive_full_gate.csv"
  if [[ -s "$result" ]]; then
    echo "KEEP completed adaptive evaluation shard: $result"
    continue
  fi
  python scripts/run_evaluation.py \
    --methods xfeat \
    --profile full_gate \
    --device cuda \
    --seed 0 \
    --checkpoint "$RUN_ROOT/training/best.pt" \
    --top-k 1024 \
    --inference-batch-size 16 \
    --num-shards "$NUM_SHARDS" \
    --shard-index "$shard" \
    --cpu-threads 2 \
    --output-root "$output" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

python scripts/merge_evaluation_shards.py \
  --inputs "$RUN_ROOT/evaluation"/shard*/cirfeat_frequency_gated_adaptive_full_gate.csv \
  --output "$RUN_ROOT/evaluation/cirfeat_frequency_gated_adaptive_full_gate.csv"

python - "$RUN_ROOT" "$EXTRA_ROOT" <<'PY'
import json
import sys
from pathlib import Path
import pandas as pd

root, extra = map(Path, sys.argv[1:])
baseline = pd.read_csv(extra / "evaluation/baseline/xfeat_full_gate_v2.csv")
candidate = pd.read_csv(
    root / "evaluation/cirfeat_frequency_gated_adaptive_full_gate.csv"
)
keys = ["sequence", "sequence_type", "target_index", "corruption", "severity"]
if len(candidate) != 6380 or not baseline[keys].astype(str).equals(
    candidate[keys].astype(str)
):
    raise SystemExit("adaptive pairing validation failed")
if not (baseline["seed"].to_numpy() == candidate["seed"].to_numpy()).all():
    raise SystemExit("adaptive corruption seeds differ")
(root / "analysis/validation.json").write_text(
    json.dumps({"status": "PASS", "rows": len(candidate), "paired": True}, indent=2)
)
PY

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$RUN_ROOT/completed_utc.txt"
find "$RUN_ROOT" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum > "$RUN_ROOT/SHA256SUMS"
tar -czf "${RUN_ROOT}.tar.gz" "$RUN_ROOT"
sha256sum "${RUN_ROOT}.tar.gz" > "${RUN_ROOT}.tar.gz.sha256"
echo "PASS: adaptive calibration trained, evaluated, and archived."
