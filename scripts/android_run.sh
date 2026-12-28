#!/usr/bin/env bash
set -euo pipefail

# Run the llama.cpp benchmark on the phone and copy the results back.
#
# Usage:
#   ./scripts/android_run.sh                      # CPU
#   ./scripts/android_run.sh --n-gpu-layers -1    # Vulkan
#   ./scripts/android_run.sh --power-source battery

cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f .env ]] && source .env

PHONE_HOST="${PHONE_HOST:?Set PHONE_HOST (in .env or the environment) - see .env.example}"
PHONE_PORT="${PHONE_PORT:-8022}"
SSH_TARGET="${PHONE_USER:+$PHONE_USER@}${PHONE_HOST}"
DEVICE_NAME="${DEVICE_NAME:-phone}"

REGEN_PROMPTS=0
KEEP_REMOTE=0
N_GPU_LAYERS=0
N_UBATCH_FLAG=""
POWER_SOURCE="ac"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --device-name) DEVICE_NAME="$2"; shift 2 ;;
    --regenerate-prompts) REGEN_PROMPTS=1; shift ;;
    --keep-remote) KEEP_REMOTE=1; shift ;;
    --n-gpu-layers) N_GPU_LAYERS="$2"; shift 2 ;;
    --n-ubatch) N_UBATCH_FLAG="--n-ubatch $2"; shift 2 ;;
    --power-source) POWER_SOURCE="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ "$POWER_SOURCE" != "ac" && "$POWER_SOURCE" != "battery" ]]; then
  echo "--power-source must be 'ac' or 'battery' (got: $POWER_SOURCE)" >&2
  exit 1
fi

if [[ $REGEN_PROMPTS -eq 1 || ! -f phone_prompts.json ]]; then
  echo "=== Generating phone_prompts.json (needs .venv - see requirements.txt) ==="
  source .venv/bin/activate
  python3 scripts/generate_phone_prompts.py --out phone_prompts.json
fi

TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
DEVICE_SLUG="$(echo "$DEVICE_NAME" | sed -E 's/[^A-Za-z0-9._-]+/_/g; s/^[._]+|[._]+$//g')"
if [[ "$N_GPU_LAYERS" == "0" ]]; then
  ENGINE="llamacpp-cpu"
else
  ENGINE="llamacpp-vulkan"
fi
REMOTE_BASE='$HOME/edge-llm-bench'
REMOTE_RUN_DIR="${REMOTE_BASE}/runs/${TIMESTAMP}"
LOCAL_RESULT_DIR="results/${DEVICE_SLUG}/${ENGINE}/${POWER_SOURCE}/${TIMESTAMP}"

echo "=== Run: ${TIMESTAMP} (device=${DEVICE_NAME}, engine=${ENGINE}, power_source=${POWER_SOURCE}) ==="

echo "--- Creating remote run directory ---"
# shellcheck disable=SC2029  # $REMOTE_RUN_DIR is meant to expand remotely (uses $HOME on the phone)
ssh -p "$PHONE_PORT" "$SSH_TARGET" "mkdir -p \"$REMOTE_RUN_DIR\""

echo "--- Copying run_llamacpp_scenario.py + phone_prompts.json into it ---"
scp -P "$PHONE_PORT" run_llamacpp_scenario.py phone_prompts.json \
  "$SSH_TARGET:${REMOTE_RUN_DIR}/"

# A Vulkan build still uses the GPU with 0 offloaded layers unless it is hidden.
CPU_ONLY_ENV=""
if [[ "$N_GPU_LAYERS" == "0" ]]; then
  CPU_ONLY_ENV='GGML_VK_VISIBLE_DEVICES="" '
fi

echo "--- Running benchmark on phone ---"
# shellcheck disable=SC2029
ssh -p "$PHONE_PORT" "$SSH_TARGET" "
  set -e
  cd \"$REMOTE_RUN_DIR\"
  ${CPU_ONLY_ENV}python3 run_llamacpp_scenario.py \
    --device-name '$DEVICE_NAME' \
    --models-dir \"${REMOTE_BASE}/models\" \
    --prompts-file phone_prompts.json \
    --n-gpu-layers $N_GPU_LAYERS \
    $N_UBATCH_FLAG \
    --output-dir .
"

echo "--- Copying results back to ${LOCAL_RESULT_DIR} ---"
mkdir -p "$(dirname "$LOCAL_RESULT_DIR")"
scp -P "$PHONE_PORT" -r "$SSH_TARGET:${REMOTE_RUN_DIR}" "$LOCAL_RESULT_DIR"

if [[ $KEEP_REMOTE -eq 0 ]]; then
  echo "--- Removing remote run directory (pass --keep-remote to keep it) ---"
  # shellcheck disable=SC2029
  ssh -p "$PHONE_PORT" "$SSH_TARGET" "rm -rf \"$REMOTE_RUN_DIR\""
fi

echo ""
echo "=== Done: ${LOCAL_RESULT_DIR} ==="
echo "In notebooks/analyze_on_device.ipynb:"
echo "  RUN_DIR = \"../${LOCAL_RESULT_DIR}\""
echo "  SCENARIO_NAME = \"phone_mode_sweep\""
