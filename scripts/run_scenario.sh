#!/usr/bin/env bash
set -euo pipefail

# Usage: ./scripts/run_scenario.sh <scenario> [--timestamp]

source .venv/bin/activate

if [[ $# -eq 0 ]] || [[ "$1" == --* ]]; then
  python3 main.py "$@"
else
  SCENARIO=$1
  shift || true
  python3 main.py --scenario "$SCENARIO" "$@"
fi
