#!/usr/bin/env bash
# run.sh
# One-command runner for reviewers.

set -euo pipefail

cd "$(dirname "$0")"

# ------------------------------------------------------------
# 0) Preflight dataset check (before installing anything)
# ------------------------------------------------------------
if [[ ! -d "BCCD/train/original" || ! -d "BCCD/train/mask" || ! -d "BCCD/test/original" || ! -d "BCCD/test/mask" ]]; then
  echo
  echo "============================================================"
  echo "[ERROR] BCCD dataset not found."
  echo "============================================================"
  echo "This submission intentionally does NOT include the Kaggle dataset."
  echo
  echo "Please download it and place it here as:"
  echo "  $(pwd)/BCCD/"
  echo "    train/original/"
  echo "    train/mask/"
  echo "    test/original/"
  echo "    test/mask/"
  echo
  echo "Kaggle dataset:"
  echo "  https://www.kaggle.com/datasets/jeetblahiri/bccd-dataset-with-mask/data"
  echo
  echo "Then re-run:"
  echo "  bash run.sh"
  echo "============================================================"
  echo
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ ! -d ".venv" ]; then
  echo "[INFO] Creating virtual environment at .venv"
  "$PYTHON_BIN" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip

echo "[INFO] Installing requirements..."
pip install -r requirements.txt

echo "[INFO] Ensuring eval-only notebook exists..."
python make_eval_notebook.py

echo "[INFO] Running notebook (EVAL ONLY)..."
export EVAL_ONLY=1
# Optional: force regenerate COCO dt/gt using the .pt model (slower):
# export REGEN_COCO=1
python run_notebook.py "$@"
