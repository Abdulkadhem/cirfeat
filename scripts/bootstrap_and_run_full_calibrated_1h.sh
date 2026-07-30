#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/cirfeat}"
cd "$PROJECT_ROOT"

if [[ -f /venv/main/bin/activate ]]; then
  source /venv/main/bin/activate
fi

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in the selected Vast image")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}")
PY

python -m pip install -e '.[analysis]'
if [[ ! -d data/hpatches ]] || [[ $(find data/hpatches -mindepth 1 -maxdepth 1 -type d | wc -l) -ne 116 ]]; then
  python scripts/download_data.py hpatches
fi
chmod +x scripts/*.sh
exec bash scripts/run_full_calibrated_1h.sh
