#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${BRUCE_PYTHON:-}" ]]; then
  interpreter="$BRUCE_PYTHON"
elif [[ -x /home/user/miniconda3/envs/nudt/bin/python ]]; then
  interpreter=/home/user/miniconda3/envs/nudt/bin/python
else
  interpreter=python3
fi
exec "$interpreter" tools/simulation_project.py "$@"
