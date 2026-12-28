#!/usr/bin/env bash
set -euo pipefail

# Run the vLLM scenarios for one model.
#
# Usage: ./scripts/run_vllm_comparison.sh <model-name>

MODEL_NAME="${1:?Usage: $0 <model-name> (e.g. Qwen2.5-0.5B-Instruct)}"

# vLLM needs the ninja binary from its environment on PATH.
export PATH="$(pwd)/.venv-vllm/bin:${PATH}"

SCENARIOS=(
  vllm_batch_sweep
  vllm_prompt_sweep
)

echo "=== Starting shared run session (${MODEL_NAME}, vLLM engine) ==="
.venv-vllm/bin/python run_vllm_scenario.py --timestamp --model-name "${MODEL_NAME}"

for scenario in "${SCENARIOS[@]}"; do
  echo ""
  echo "=== Running ${scenario} (vLLM, ${MODEL_NAME}) ==="
  .venv-vllm/bin/python run_vllm_scenario.py --timestamp --scenario "${scenario}" --model-name "${MODEL_NAME}"
done

echo ""
echo "=== vLLM comparison scenarios finished for ${MODEL_NAME} ==="
