#!/usr/bin/env bash
set -euo pipefail

# Runs on the Mac; started by mac_install.sh.

BASE_DIR="$HOME/edge-llm-bench"
MODELS_DIR="$BASE_DIR/models"
RUNS_DIR="$BASE_DIR/runs"

if [[ "${1:-}" == "--fresh" ]]; then
  echo "=== --fresh: removing $BASE_DIR ==="
  rm -rf "$BASE_DIR"
fi

mkdir -p "$MODELS_DIR" "$RUNS_DIR"

echo "=== Homebrew prerequisites ==="
brew install python@3.12 cmake   # no-ops cleanly if already installed

echo ""
echo "=== Base install complete ==="
echo "Base dir:   $BASE_DIR"
echo "Models dir: $MODELS_DIR (populated separately by scripts/mac_install.sh via scp)"
