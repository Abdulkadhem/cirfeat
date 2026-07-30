#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/cirfeat}"
FULL_ROOT="${FULL_ROOT:-outputs/vast_full_calibrated_v2_20260728}"
RUN_ROOT="${RUN_ROOT:-outputs/vast_extra_seeds_20260728}"
NUM_SHARDS="${NUM_SHARDS:-2}"
CPU_THREADS="${CPU_THREADS:-2}"
INFERENCE_BATCH_SIZE="${INFERENCE_BATCH_SIZE:-16}"

cd "$PROJECT_ROOT"
source /venv/main/bin/activate
export OMP_NUM_THREADS="$CPU_THREADS"
export OPENBLAS_NUM_THREADS="$CPU_THREADS"
export MKL_NUM_THREADS="$CPU_THREADS"
export NUMEXPR_NUM_THREADS="$CPU_THREADS"

test -f "$FULL_ROOT/analysis/validation.json"
grep -q '"status": "PASS"' "$FULL_ROOT/analysis/validation.json"
mkdir -p "$RUN_ROOT"/{training,checkpoints,evaluation,analysis}
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$RUN_ROOT/started_utc.txt"

if [[ -f "$RUN_ROOT/FORCE_FINALIZE_AT_10_EPOCHS" ]] &&
   [[ -s "$RUN_ROOT/training/seed3/best.pt" ]] &&
   [[ -s "$RUN_ROOT/training/seed4/best.pt" ]]; then
  echo "KEEP budgeted 10-epoch seed checkpoints and continue to evaluation"
else
  pids=()
  for seed in 3 4; do
    python scripts/train_adapter.py \
      --config configs/train_frequency_gated.yaml \
      --device cuda \
      --data-root data/coco/val2017 \
      --output-directory "$RUN_ROOT/training/seed${seed}" \
      --batch-size 32 \
      --workers 6 \
      --seed "$seed" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
fi

for seed in 3 4; do
  python scripts/make_scaled_checkpoints.py \
    --source "$RUN_ROOT/training/seed${seed}/best.pt" \
    --destination "$RUN_ROOT/checkpoints/rho025_seed${seed}.pt" \
    --alpha 0.25
done

python scripts/extract_full_gate_from_full.py \
  --input "$FULL_ROOT/baseline/xfeat_full.csv" \
  --output "$RUN_ROOT/evaluation/baseline/xfeat_full_gate_v2.csv"

pids=()
for seed in 3 4; do
  for shard in $(seq 0 $((NUM_SHARDS - 1))); do
    output="$RUN_ROOT/evaluation/seed${seed}/shard${shard}"
    mkdir -p "$output"
    python scripts/run_evaluation.py \
      --methods xfeat \
      --profile full_gate \
      --device cuda \
      --seed 0 \
      --checkpoint "$RUN_ROOT/checkpoints/rho025_seed${seed}.pt" \
      --top-k 1024 \
      --inference-batch-size "$INFERENCE_BATCH_SIZE" \
      --num-shards "$NUM_SHARDS" \
      --shard-index "$shard" \
      --cpu-threads "$CPU_THREADS" \
      --output-root "$output" &
    pids+=("$!")
  done
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

for seed in 3 4; do
  python scripts/merge_evaluation_shards.py \
    --inputs "$RUN_ROOT/evaluation/seed${seed}"/shard*/cirfeat_frequency_gated_full_gate.csv \
    --output "$RUN_ROOT/evaluation/seed${seed}/cirfeat_frequency_gated_full_gate.csv"
done

python - "$RUN_ROOT" <<'PY'
import json
import sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1])
baseline = pd.read_csv(root / "evaluation/baseline/xfeat_full_gate_v2.csv")
keys = ["sequence", "sequence_type", "target_index", "corruption", "severity"]
rows = []
for seed in (3, 4):
    path = root / f"evaluation/seed{seed}/cirfeat_frequency_gated_full_gate.csv"
    frame = pd.read_csv(path)
    if len(frame) != 6380 or not baseline[keys].astype(str).equals(frame[keys].astype(str)):
        raise SystemExit(f"seed{seed} pairing validation failed")
    if not (baseline["seed"].to_numpy() == frame["seed"].to_numpy()).all():
        raise SystemExit(f"seed{seed} corruption seeds differ")
    rows.append({"seed": seed, "rows": len(frame), "paired": True})
(root / "analysis/validation.json").write_text(
    json.dumps(
        {
            "status": "PASS",
            "training_budget": "10_epochs_budgeted"
            if (root / "FORCE_FINALIZE_AT_10_EPOCHS").exists()
            else "20_epochs_full",
            "candidates": rows,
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
echo "PASS: extra seeds 3 and 4 trained, calibrated, evaluated, and archived."
