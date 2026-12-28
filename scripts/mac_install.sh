#!/usr/bin/env bash
set -euo pipefail

# Prepare the Mac over SSH and copy models/*.gguf to it. Safe to re-run.
#
# Usage: ./scripts/mac_install.sh [--fresh]

cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -f .env ]] && source .env

MAC_HOST="${MAC_HOST:?Set MAC_HOST (in .env or the environment) - see .env.example}"
MAC_PORT="${MAC_PORT:-22}"
SSH_TARGET="${MAC_USER:+$MAC_USER@}${MAC_HOST}"

echo "=== Deploying install script to $SSH_TARGET:$MAC_PORT ==="
scp -P "$MAC_PORT" scripts/mac_remote_install.sh "$SSH_TARGET:~/mac_remote_install.sh"

echo "=== Running install on Mac (Homebrew prerequisites + directory setup) ==="
ssh -p "$MAC_PORT" "$SSH_TARGET" "bash ~/mac_remote_install.sh ${1:-}"

echo "=== Syncing GGUF models (skips any already present and correctly sized) ==="
REMOTE_MODELS_DIR='$HOME/edge-llm-bench/models'
shopt -s nullglob
for f in models/*.gguf; do
  filename="$(basename "$f")"
  local_size=$(stat -c%s "$f")
  # shellcheck disable=SC2029  # remote path is meant to expand remotely ($HOME on the Mac)
  remote_size=$(ssh -p "$MAC_PORT" "$SSH_TARGET" "stat -f%z \"${REMOTE_MODELS_DIR}/${filename}\" 2>/dev/null || echo 0")
  if [[ "$remote_size" == "$local_size" ]]; then
    echo "  $filename already present and correctly sized, skipping"
  else
    echo "  copying $filename ($((local_size / 1024 / 1024)) MB)"
    scp -P "$MAC_PORT" "$f" "$SSH_TARGET:${REMOTE_MODELS_DIR}/${filename}"
  fi
done
shopt -u nullglob

echo ""
echo "=== Install complete ==="
