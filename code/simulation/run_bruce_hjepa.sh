#!/usr/bin/env bash
# Offline integration experiment. Does not connect to Khadas or enable motors.
set -euo pipefail
task_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
task_python="${BRUCE_HJEPA_PYTHON:-/home/user/miniconda3/envs/hjepa/bin/python}"
task_output="${1:?Usage: bash scripts/run_bruce_hjepa.sh NEW_OUTPUT_DIRECTORY [EPOCHS]}"
task_epochs="${2:-40}"
cd -- "$task_repo_root"
"$task_python" scripts/bruce_hjepa.py prepare \
  --source "$task_repo_root/output/bruce_hjepa_20261204/diverse_dataset/native_crossing_13.h5" \
  --out "$task_output" --action-space task \
  --train-episodes 0 1 2 5 6 7 8 --val-episodes 3 4 9 10 --test-episodes 11 12
for task_level in 3 1; do
  "$task_python" scripts/bruce_hjepa.py train --out "$task_output" --epochs "$task_epochs" --levels "$task_level"
  "$task_python" scripts/bruce_hjepa.py evaluate --out "$task_output" \
    --checkpoint "$task_output/l${task_level}_seed42/last.pt"
done
"$task_python" scripts/bruce_hjepa_report.py --experiment "$task_output" --out "$task_output"
