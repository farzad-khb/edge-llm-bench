#!/usr/bin/env bash
set -euo pipefail

# Run the llama.cpp benchmark on the Mac and copy the results back.
#
# Usage:
#   ./scripts/mac_run.sh                      # CPU
#   ./scripts/mac_run.sh --n-gpu-layers -1    # Metal

cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f .env ]] && source .env

MAC_HOST="${MAC_HOST:?Set MAC_HOST (in .env or the environment) - see .env.example}"
MAC_PORT="${MAC_PORT:-22}"
SSH_TARGET="${MAC_USER:+$MAC_USER@}${MAC_HOST}"
MAC_DEVICE_NAME="${MAC_DEVICE_NAME:-macbook}"

KEEP_REMOTE=0
N_GPU_LAYERS=0
N_UBATCH_FLAG=""
PROMPT_LENGTH=256
MAX_NEW_TOKENS=64
RUNS_PER_CONFIG=20
POWER_SOURCE="ac"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --device-name) MAC_DEVICE_NAME="$2"; shift 2 ;;
    --keep-remote) KEEP_REMOTE=1; shift ;;
    --n-gpu-layers) N_GPU_LAYERS="$2"; shift 2 ;;
    --n-ubatch) N_UBATCH_FLAG="--n-ubatch $2"; shift 2 ;;
    --prompt-length) PROMPT_LENGTH="$2"; shift 2 ;;
    --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
    --runs-per-config) RUNS_PER_CONFIG="$2"; shift 2 ;;
    --power-source) POWER_SOURCE="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ "$POWER_SOURCE" != "ac" && "$POWER_SOURCE" != "battery" ]]; then
  echo "--power-source must be 'ac' or 'battery' (got: $POWER_SOURCE)" >&2
  exit 1
fi

if [[ ! -f phone_prompts.json ]]; then
  echo "=== Generating phone_prompts.json (needs .venv - see requirements.txt) ==="
  source .venv/bin/activate
  python3 scripts/generate_phone_prompts.py --out phone_prompts.json
fi

TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
DEVICE_SLUG="$(echo "$MAC_DEVICE_NAME" | sed -E 's/[^A-Za-z0-9._-]+/_/g; s/^[._]+|[._]+$//g')"
if [[ "$N_GPU_LAYERS" == "0" ]]; then
  ENGINE="llamacpp-cpu"
else
  ENGINE="llamacpp-metal"
fi
REMOTE_BASE='$HOME/edge-llm-bench'
REMOTE_RUN_DIR="${REMOTE_BASE}/runs/${TIMESTAMP}"
LOCAL_RESULT_DIR="results/${DEVICE_SLUG}/${ENGINE}/${POWER_SOURCE}/${TIMESTAMP}"

echo "=== Run: ${TIMESTAMP} (device=${MAC_DEVICE_NAME}, engine=${ENGINE}, n_gpu_layers=${N_GPU_LAYERS}, power_source=${POWER_SOURCE}) ==="

echo "--- Creating remote run directory ---"
# shellcheck disable=SC2029  # $REMOTE_RUN_DIR is meant to expand remotely (uses $HOME on the Mac)
ssh -p "$MAC_PORT" "$SSH_TARGET" "mkdir -p \"$REMOTE_RUN_DIR\""

echo "--- Copying run_llamacpp_scenario.py + phone_prompts.json into it ---"
scp -P "$MAC_PORT" run_llamacpp_scenario.py phone_prompts.json \
  "$SSH_TARGET:${REMOTE_RUN_DIR}/"

echo "--- Running benchmark on Mac ---"
# shellcheck disable=SC2029
ssh -p "$MAC_PORT" "$SSH_TARGET" "
  set -e
  source \"${REMOTE_BASE}/.venv-llamacpp/bin/activate\"
  cd \"$REMOTE_RUN_DIR\"
  python3 run_llamacpp_scenario.py \
    --device-name '$MAC_DEVICE_NAME' \
    --models-dir \"${REMOTE_BASE}/models\" \
    --prompts-file phone_prompts.json \
    --prompt-length $PROMPT_LENGTH \
    --max-new-tokens $MAX_NEW_TOKENS \
    --runs-per-config $RUNS_PER_CONFIG \
    --n-gpu-layers $N_GPU_LAYERS \
    $N_UBATCH_FLAG \
    --output-dir .
"

echo "--- Copying results back to ${LOCAL_RESULT_DIR} ---"
mkdir -p "$(dirname "$LOCAL_RESULT_DIR")"
scp -P "$MAC_PORT" -r "$SSH_TARGET:${REMOTE_RUN_DIR}" "$LOCAL_RESULT_DIR"

if [[ $KEEP_REMOTE -eq 0 ]]; then
  echo "--- Removing remote run directory (pass --keep-remote to keep it) ---"
  # shellcheck disable=SC2029
  ssh -p "$MAC_PORT" "$SSH_TARGET" "rm -rf \"$REMOTE_RUN_DIR\""
fi

echo ""
echo "=== Done: ${LOCAL_RESULT_DIR} ==="
echo "In notebooks/analyze_on_device.ipynb:"
echo "  RUN_DIR = \"../${LOCAL_RESULT_DIR}\""
echo "  SCENARIO_NAME = \"phone_mode_sweep\""
