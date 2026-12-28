#!/usr/bin/env bash
set -euo pipefail

# Run all transformers scenarios for one model into one run directory.
#
# Usage: ./scripts/run_all_scenarios.sh [--model-name <name>]

source .venv/bin/activate

MODEL_NAME=""
INIT_ARGS=()
SCENARIO_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-name)
      MODEL_NAME="$2"
      INIT_ARGS+=("$1" "$2")
      SCENARIO_ARGS+=("$1" "$2")
      shift 2
      ;;
    --model-name=*)
      MODEL_NAME="${1#--model-name=}"
      INIT_ARGS+=("$1")
      SCENARIO_ARGS+=("$1")
      shift
      ;;
    --config)
      INIT_ARGS+=("$1" "$2")
      SCENARIO_ARGS+=("$1" "$2")
      shift 2
      ;;
    --config=*)
      INIT_ARGS+=("$1")
      SCENARIO_ARGS+=("$1")
      shift
      ;;
    *)
      SCENARIO_ARGS+=("$1")
      shift
      ;;
  esac
done

echo "=== Starting shared run session ==="
python3 main.py --timestamp "${INIT_ARGS[@]}"

SCENARIOS=(
  prompt_length_sweep
  generation_length_sweep
  batch_sweep
  mode_sweep
  code_completion_sweep
)

for scenario in "${SCENARIOS[@]}"; do
  if [[ "${scenario}" == "code_completion_sweep" && "${MODEL_NAME}" == *TinyLlama* ]]; then
    echo ""
    echo "=== Skipping ${scenario}: TinyLlama's 2048-token context can't fit its up-to-4096-token prompts ==="
    continue
  fi
  echo ""
  echo "=== Running ${scenario} ==="
  python3 main.py --timestamp --scenario "${scenario}" "${SCENARIO_ARGS[@]}"
done

echo ""
echo "=== All scenarios finished ==="
