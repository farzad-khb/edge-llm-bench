#!/usr/bin/env bash
set -euo pipefail

# Run the OPT-1.3B (multi-head attention) scenarios.

source .venv/bin/activate

SCENARIOS=(
  opt_prompt_sweep
  opt_decode_sweep
  opt_batch_sweep
)

echo "=== Starting shared run session (opt-1.3b) ==="
python3 main.py --timestamp --model-name opt-1.3b

for scenario in "${SCENARIOS[@]}"; do
  echo ""
  echo "=== Running ${scenario} ==="
  python3 main.py --timestamp --scenario "${scenario}"
done

echo ""
echo "=== MHA comparison scenarios finished ==="
