# edge-llm-bench

Measures prefill and decode performance of small language models on consumer hardware: laptop GPUs and CPUs, Apple Silicon, and Android phones.

It records TTFT, TPOT, per-step decode times, throughput, memory and power while varying prompt length, generation length, batch size and precision. Three engines are supported: Hugging Face transformers, vLLM and llama.cpp.

## Setup

Python 3.10+ on Linux with an NVIDIA GPU:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 download_model.py Qwen/Qwen2.5-0.5B-Instruct
```

Models are stored in `/opt/ai/models`, which must be writable. The first run downloads the ShareGPT dataset (about 1 GB).

vLLM needs its own environment:

```bash
python3 -m venv .venv-vllm
.venv-vllm/bin/pip install vllm ninja psutil nvidia-ml-py pyyaml httpx
```

## Usage

Scenarios are defined in `config/scenarios.yaml`.

```bash
# one scenario
python3 main.py --scenario prompt_length_sweep

# all transformers scenarios for one model
./scripts/run_all_scenarios.sh --model-name Qwen2.5-0.5B-Instruct

# vLLM
./scripts/run_vllm_comparison.sh Qwen2.5-0.5B-Instruct
```

On battery, add `--power-source battery`. On a machine without a battery, use `--skip-power-check`.

### Android

Install Termux, start `sshd` in it, copy `.env.example` to `.env` and fill in the phone's address.

```bash
./scripts/android_install.sh
./scripts/android_run.sh
```

`--n-gpu-layers -1` uses the GPU and needs a Vulkan build of llama-cpp-python.

### macOS

Enable Remote Login and fill in the Mac's address in `.env`. `mac_install.sh` copies the GGUF files in `models/` to the Mac. The Python environments are created by hand in `~/edge-llm-bench` on the Mac: `.venv-llamacpp` with llama-cpp-python, and `.venv-mac` with the packages from `requirements.txt` that support macOS.

```bash
./scripts/mac_install.sh
./scripts/mac_run.sh --n-gpu-layers -1                # llama.cpp, Metal
./scripts/mac_mps_run.sh mac_mps_prompt_sweep         # transformers, MPS
```

Power readings on macOS need passwordless `sudo` for `/usr/bin/powermetrics`.

## Output

Results are written to `results/<device>/<engine>/<power source>/`:

| File | Content |
|---|---|
| `<scenario>.csv` | one row per run |
| `<scenario>_steps.csv` | time of every decode step |
| `<scenario>_requests.csv` | per-request latency (vLLM) |
| `<scenario>_sys.csv` | GPU, CPU and memory samples |
| `<scenario>_meta.json` | software versions and scenario settings |

The notebooks in `notebooks/` plot these files.

## Limitations

- Batching in the transformers loop is static, so its numbers do not represent a serving system.
- In `mode_sweep`, a mode that runs out of GPU memory is skipped. The 4-bit mode can hang after that; run it separately in that case.

## License

MIT
