#!/usr/bin/env bash
set -euo pipefail

# Run all mac_mps_* scenarios for one model on the Mac, in a detached process.
#
# Usage: ./scripts/mac_mps_run_all.sh --model-name <hub-id> [--power-source ac|battery]

cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f .env ]] && source .env

MAC_HOST="${MAC_HOST:?Set MAC_HOST (in .env or the environment) - see .env.example}"
MAC_PORT="${MAC_PORT:-22}"
SSH_TARGET="${MAC_USER:+$MAC_USER@}${MAC_HOST}"
MAC_DEVICE_NAME="${MAC_DEVICE_NAME:-macbook}"

MODEL_NAME=""
POWER_SOURCE="ac"
KEEP_REMOTE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    --power-source) POWER_SOURCE="$2"; shift 2 ;;
    --keep-remote) KEEP_REMOTE=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

MODEL_NAME="${MODEL_NAME:?Usage: $0 --model-name <full-hub-id> [--power-source ac|battery] [--keep-remote]}"
if [[ "$POWER_SOURCE" != "ac" && "$POWER_SOURCE" != "battery" ]]; then
  echo "--power-source must be 'ac' or 'battery' (got: $POWER_SOURCE)" >&2
  exit 1
fi

MODEL_SLUG="$(echo "$MODEL_NAME" | sed -E 's#.*/##; s/[^A-Za-z0-9._-]+/_/g; s/^[._]+|[._]+$//g')"
DEVICE_SLUG="$(echo "$MAC_DEVICE_NAME" | sed -E 's/[^A-Za-z0-9._-]+/_/g; s/^[._]+|[._]+$//g')"
REMOTE_BASE='$HOME/edge-llm-bench'
REMOTE_ROOT="${REMOTE_BASE}/results/${DEVICE_SLUG}/transformers/${POWER_SOURCE}"

SCENARIOS=(
  mac_mps_prompt_sweep
  mac_mps_decode_sweep
  mac_mps_batch_sweep
  mac_mps_mode_sweep
  mac_mps_code_completion_sweep
)
RUN_SCENARIOS=()
for scenario in "${SCENARIOS[@]}"; do
  if [[ "$scenario" == "mac_mps_code_completion_sweep" && "$MODEL_NAME" == *TinyLlama* ]]; then
    echo "=== Skipping ${scenario}: TinyLlama's 2048-token context can't fit its up-to-4096-token prompts ==="
    continue
  fi
  if [[ "$scenario" == "mac_mps_mode_sweep" && "$MODEL_NAME" == *1.5B* ]]; then
    echo "=== Skipping ${scenario}: Qwen2.5-1.5B's fp32 modes need more than 8 GB of memory ==="
    continue
  fi
  RUN_SCENARIOS+=("$scenario")
done
echo "=== Scenarios for ${MODEL_NAME}: ${RUN_SCENARIOS[*]} ==="

echo "--- Copying current src/, main.py, config/scenarios.yaml to the Mac ---"
ssh -p "$MAC_PORT" "$SSH_TARGET" "mkdir -p ${REMOTE_BASE}/src ${REMOTE_BASE}/config"
scp -P "$MAC_PORT" -q src/*.py "$SSH_TARGET:${REMOTE_BASE}/src/"
scp -P "$MAC_PORT" -q main.py "$SSH_TARGET:${REMOTE_BASE}/"
scp -P "$MAC_PORT" -q config/scenarios.yaml "$SSH_TARGET:${REMOTE_BASE}/config/"

REMOTE_LOG="/tmp/mac_mps_run_all_${MODEL_SLUG}_${POWER_SOURCE}.log"
REMOTE_SCRIPT="
set -e
cd \"${REMOTE_BASE}\"
source .venv-mac/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 main.py --timestamp --new-run --model-name '${MODEL_NAME}' --device-name '${MAC_DEVICE_NAME}' --power-source ${POWER_SOURCE}
$(for s in "${RUN_SCENARIOS[@]}"; do echo "python3 main.py --timestamp --scenario ${s} --model-name '${MODEL_NAME}' --device-name '${MAC_DEVICE_NAME}' --power-source ${POWER_SOURCE}"; done)
"

LOCAL_TMP_SCRIPT="$(mktemp)"
echo "${REMOTE_SCRIPT}" > "${LOCAL_TMP_SCRIPT}"
REMOTE_SCRIPT_PATH="${REMOTE_BASE}/.mac_mps_run_all_${MODEL_SLUG}.sh"
scp -P "$MAC_PORT" -q "${LOCAL_TMP_SCRIPT}" "$SSH_TARGET:${REMOTE_SCRIPT_PATH}"
rm -f "${LOCAL_TMP_SCRIPT}"

echo "--- Launching detached (all scenarios, one session) ---"
# shellcheck disable=SC2029
REMOTE_PID="$(ssh -p "$MAC_PORT" "$SSH_TARGET" "rm -f '${REMOTE_LOG}'; nohup bash ${REMOTE_SCRIPT_PATH} > '${REMOTE_LOG}' 2>&1 & disown; echo \$!")"
echo "Remote PID: ${REMOTE_PID}, log: ${REMOTE_LOG}"

echo "--- Polling (short-lived SSH checks, not one held-open connection) ---"
while ssh -o ConnectTimeout=8 -p "$MAC_PORT" "$SSH_TARGET" "ps -p ${REMOTE_PID} > /dev/null 2>&1"; do
  sleep 15
done
echo "--- Remote process exited ---"
# shellcheck disable=SC2029
ssh -p "$MAC_PORT" "$SSH_TARGET" "tail -c 2000 '${REMOTE_LOG}'"

echo "--- Resolving the session timestamp actually used ---"
# shellcheck disable=SC2029
TIMESTAMP="$(ssh -p "$MAC_PORT" "$SSH_TARGET" "python3 -c \"import json; print(json.load(open('${REMOTE_ROOT}/${MODEL_SLUG}/.active_run'))['timestamp'])\"")"
REMOTE_OUTPUT_DIR="${REMOTE_ROOT}/${MODEL_SLUG}/${TIMESTAMP}"
LOCAL_OUTPUT_DIR="results/${DEVICE_SLUG}/transformers/${POWER_SOURCE}/${MODEL_SLUG}/${TIMESTAMP}"
echo "Session timestamp: ${TIMESTAMP}"

echo "--- Copying results back to ${LOCAL_OUTPUT_DIR} ---"
mkdir -p "$(dirname "$LOCAL_OUTPUT_DIR")"
scp -P "$MAC_PORT" -qr "$SSH_TARGET:${REMOTE_OUTPUT_DIR}" "$LOCAL_OUTPUT_DIR"
scp -P "$MAC_PORT" -q "$SSH_TARGET:${REMOTE_ROOT}/${MODEL_SLUG}/.active_run" "$(dirname "$LOCAL_OUTPUT_DIR")/.active_run"

ssh -p "$MAC_PORT" "$SSH_TARGET" "rm -f ${REMOTE_SCRIPT_PATH}"
if [[ $KEEP_REMOTE -eq 0 ]]; then
  echo "--- Removing remote output directory (pass --keep-remote to keep it) ---"
  ssh -p "$MAC_PORT" "$SSH_TARGET" "rm -rf '${REMOTE_OUTPUT_DIR}' '${REMOTE_LOG}'"
fi

echo ""
echo "=== Done: ${LOCAL_OUTPUT_DIR} ==="
ls "$LOCAL_OUTPUT_DIR"
