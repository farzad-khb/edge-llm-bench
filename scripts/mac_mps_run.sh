#!/usr/bin/env bash
set -euo pipefail

# Run one mac_mps_* scenario on the Mac and copy the results back.
#
# Usage: ./scripts/mac_mps_run.sh <scenario> [--model-name <hub-id>] [--power-source ac|battery]

cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f .env ]] && source .env

MAC_HOST="${MAC_HOST:?Set MAC_HOST (in .env or the environment) - see .env.example}"
MAC_PORT="${MAC_PORT:-22}"
SSH_TARGET="${MAC_USER:+$MAC_USER@}${MAC_HOST}"
MAC_DEVICE_NAME="${MAC_DEVICE_NAME:-macbook}"

SCENARIO="${1:?Usage: ./scripts/mac_mps_run.sh <scenario-name> [--model-name <hub-id>] [--keep-remote] [--power-source ac|battery]}"
shift
KEEP_REMOTE=0
MODEL_NAME_OVERRIDE=""
POWER_SOURCE="ac"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --keep-remote) KEEP_REMOTE=1; shift ;;
    --model-name) MODEL_NAME_OVERRIDE="$2"; shift 2 ;;
    --power-source) POWER_SOURCE="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ "$POWER_SOURCE" != "ac" && "$POWER_SOURCE" != "battery" ]]; then
  echo "--power-source must be 'ac' or 'battery' (got: $POWER_SOURCE)" >&2
  exit 1
fi

if [[ -n "$MODEL_NAME_OVERRIDE" ]]; then
  MODEL_NAME="$MODEL_NAME_OVERRIDE"
else
  MODEL_NAME="$(python3 -c "
import sys
sys.path.insert(0, '.')
from src.scenarios import get_scenario
print(get_scenario('$SCENARIO')['model_name'])
")"
fi
MODEL_SLUG="$(echo "$MODEL_NAME" | sed -E 's#.*/##; s/[^A-Za-z0-9._-]+/_/g; s/^[._]+|[._]+$//g')"
DEVICE_SLUG="$(echo "$MAC_DEVICE_NAME" | sed -E 's/[^A-Za-z0-9._-]+/_/g; s/^[._]+|[._]+$//g')"

TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
REMOTE_BASE='$HOME/edge-llm-bench'
REMOTE_OUTPUT_DIR="${REMOTE_BASE}/results/${DEVICE_SLUG}/transformers/${POWER_SOURCE}/${MODEL_SLUG}/${TIMESTAMP}"
LOCAL_OUTPUT_DIR="results/${DEVICE_SLUG}/transformers/${POWER_SOURCE}/${MODEL_SLUG}/${TIMESTAMP}"

echo "=== Run: ${TIMESTAMP} (scenario=${SCENARIO}, model=${MODEL_NAME}, device=${MAC_DEVICE_NAME}, power_source=${POWER_SOURCE}) ==="

echo "--- Copying current src/, main.py, config/scenarios.yaml to the Mac ---"
ssh -p "$MAC_PORT" "$SSH_TARGET" "mkdir -p ${REMOTE_BASE}/src ${REMOTE_BASE}/config"
scp -P "$MAC_PORT" -q src/*.py "$SSH_TARGET:${REMOTE_BASE}/src/"
scp -P "$MAC_PORT" -q main.py "$SSH_TARGET:${REMOTE_BASE}/"
scp -P "$MAC_PORT" -q config/scenarios.yaml "$SSH_TARGET:${REMOTE_BASE}/config/"

echo "--- Creating remote output directory ---"
# shellcheck disable=SC2029  # $REMOTE_OUTPUT_DIR is meant to expand remotely (uses $HOME on the Mac)
ssh -p "$MAC_PORT" "$SSH_TARGET" "mkdir -p \"$REMOTE_OUTPUT_DIR\""

MODEL_NAME_FLAG=""
if [[ -n "$MODEL_NAME_OVERRIDE" ]]; then
  MODEL_NAME_FLAG="--model-name '$MODEL_NAME_OVERRIDE'"
fi

echo "--- Running scenario on Mac ---"
# shellcheck disable=SC2029
ssh -p "$MAC_PORT" "$SSH_TARGET" "
  set -e
  cd \"${REMOTE_BASE}\"
  source .venv-mac/bin/activate
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 main.py --scenario '$SCENARIO' $MODEL_NAME_FLAG --output \"${REMOTE_OUTPUT_DIR}/${SCENARIO}.csv\"
"

echo "--- Copying results back to ${LOCAL_OUTPUT_DIR} ---"
mkdir -p "$(dirname "$LOCAL_OUTPUT_DIR")"
scp -P "$MAC_PORT" -qr "$SSH_TARGET:${REMOTE_OUTPUT_DIR}" "$LOCAL_OUTPUT_DIR"

if [[ $KEEP_REMOTE -eq 0 ]]; then
  echo "--- Removing remote output directory (pass --keep-remote to keep it) ---"
  # shellcheck disable=SC2029
  ssh -p "$MAC_PORT" "$SSH_TARGET" "rm -rf \"$REMOTE_OUTPUT_DIR\""
fi

echo ""
echo "=== Done: ${LOCAL_OUTPUT_DIR} ==="
