#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${1:-/workspace/cirfeat}"
cd "$PROJECT_ROOT"

if [[ -f /venv/main/bin/activate ]]; then
  # Vast PyTorch images keep the CUDA-enabled environment here.
  source /venv/main/bin/activate
fi

python - <<'PY'
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA runtime: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("A CUDA-enabled PyTorch image and visible NVIDIA GPU are required.")
print(f"GPU: {torch.cuda.get_device_name(0)}")
PY

python -m pip install --upgrade pip
python -m pip install -e '.[dev,analysis]'
python scripts/download_data.py all
chmod +x scripts/*.py scripts/*.sh
python -m pytest
python -m ruff check .

echo "Vast.ai bootstrap and data validation completed."
