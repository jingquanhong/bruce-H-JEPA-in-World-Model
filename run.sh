#!/usr/bin/env bash
set -euo pipefail
PROJECT_BASE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$PROJECT_BASE/code/run.sh" "$@"
