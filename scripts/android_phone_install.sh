#!/usr/bin/env bash
set -euo pipefail

# Runs on the phone; started by android_install.sh.

BASE_DIR="$HOME/edge-llm-bench"
MODELS_DIR="$BASE_DIR/models"
RUNS_DIR="$BASE_DIR/runs"

if [[ "${1:-}" == "--fresh" ]]; then
  echo "=== --fresh: removing $BASE_DIR ==="
  rm -rf "$BASE_DIR"
  pip uninstall -y llama-cpp-python 2>/dev/null || true
fi

mkdir -p "$MODELS_DIR" "$RUNS_DIR"

echo "=== Termux packages ==="
pkg update -y
pkg install -y git cmake clang make python ninja python-numpy

echo "=== Python build tooling ==="
pip install --quiet setuptools wheel scikit-build-core

echo "=== llama-cpp-python ==="
if python3 -c "import llama_cpp" 2>/dev/null; then
  echo "already installed ($(python3 -c 'import llama_cpp; print(llama_cpp.__version__)'))"
else
  echo "building from source (no prebuilt Android/Termux wheel exists)"
  CMAKE_ARGS="-DGGML_NATIVE=ON" CMAKE_GENERATOR=Ninja CMAKE_BUILD_PARALLEL_LEVEL=4 \
    pip install llama-cpp-python --no-cache-dir --no-build-isolation
fi

# llama-cpp-python does not recognize Termux's sys.platform value.
LOADER_FILE="$(python3 -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("llama_cpp").origin))')/_ctypes_extensions.py"
if ! grep -q 'sys.platform == "android"' "$LOADER_FILE"; then
  echo "=== Patching $LOADER_FILE for sys.platform == \"android\" ==="
  sed -i 's/elif sys.platform.startswith("linux") or sys.platform.startswith("freebsd"):/elif sys.platform.startswith("linux") or sys.platform.startswith("freebsd") or sys.platform == "android":/' \
    "$LOADER_FILE"
else
  echo "loader already patched"
fi

echo "=== Verifying llama_cpp imports ==="
python3 -c "import llama_cpp; print('llama_cpp', llama_cpp.__version__, 'OK')"

echo "=== GGUF models ==="
declare -A MODEL_URLS=(
  ["tinyllama-1.1b-chat-q4_k_m.gguf"]="https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
  ["qwen2.5-0.5b-instruct-q4_k_m.gguf"]="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
  ["qwen2.5-1.5b-instruct-q4_k_m.gguf"]="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
)
for filename in "${!MODEL_URLS[@]}"; do
  dest="$MODELS_DIR/$filename"
  if [[ -f "$dest" ]] && [[ $(stat -c%s "$dest" 2>/dev/null || echo 0) -gt 10000000 ]]; then
    echo "  $filename already present, skipping"
  else
    echo "  downloading $filename"
    curl -L --fail -o "$dest" "${MODEL_URLS[$filename]}"
  fi
done

echo ""
echo "=== Install complete ==="
echo "Base dir:   $BASE_DIR"
echo "Models dir: $MODELS_DIR"
ls -la "$MODELS_DIR"
