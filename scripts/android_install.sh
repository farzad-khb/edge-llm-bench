#!/usr/bin/env bash
set -euo pipefail

# Set up Termux on the phone over SSH. Safe to re-run.
#
# Usage: ./scripts/android_install.sh [--fresh]

cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f .env ]] && source .env

PHONE_HOST="${PHONE_HOST:?Set PHONE_HOST (in .env or the environment) - see .env.example}"
PHONE_PORT="${PHONE_PORT:-8022}"
SSH_TARGET="${PHONE_USER:+$PHONE_USER@}${PHONE_HOST}"

echo "=== Deploying install script to $SSH_TARGET:$PHONE_PORT ==="
scp -P "$PHONE_PORT" scripts/android_phone_install.sh "$SSH_TARGET:~/android_phone_install.sh"

echo "=== Running install on phone (first run: several minutes, mostly the"
echo "    llama-cpp-python compile and ~1.5GB of model downloads) ==="
ssh -p "$PHONE_PORT" "$SSH_TARGET" "bash ~/android_phone_install.sh ${1:-}"

echo ""
echo "=== Install complete. Next: ./scripts/android_run.sh ==="
