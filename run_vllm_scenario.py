"""Run one benchmark scenario with vLLM. Use the separate .venv-vllm environment."""

import argparse
import os

from src.power_check import check_power_source, PowerSourceMismatch
from src.run_session import model_slug, resolve_run_timestamp, create_run_session, output_path, results_root
from src.scenarios import get_scenario, load_scenarios
from src.serving_runner import write_run_metadata, update_run_metadata
from src.metrics_logger import start_background_monitor
from src.vllm_runner import (
    run_vllm_batch_sweep,
    run_vllm_prompt_length_sweep,
    TOKENIZATION_KWARGS,
)

DEFAULT_DEVICE_NAME = "laptop"
ENGINE = "vllm"


def _resolve_model_name(scenario: dict, model_name_arg, default_model_name: str) -> str:
    model_name = model_name_arg or scenario.get("model_name", default_model_name)

    local_path_candidate = os.path.expanduser(os.path.join("/opt/ai/models", model_name))
    if os.path.isdir(local_path_candidate):
        print(f"[run_vllm_scenario] Found local model at '{local_path_candidate}', using it.")
        return local_path_candidate

    print(f"[run_vllm_scenario] No local model found. Assuming '{model_name}' is a Hub ID.")
    return model_name


def _default_model_from_config(config_path) -> str:
    scenarios = load_scenarios(config_path)
    return scenarios.get("default_model_name", "Qwen2.5-0.5B-Instruct")


def _init_run_session(model_name: str, config_path, root: str) -> int:
    if not model_name:
        model_name = _default_model_from_config(config_path)
    model_name = _resolve_model_name({"model_name": model_name}, None, model_name)
    slug = model_slug(model_name)
    stamp = create_run_session(root, slug)
    run_dir = os.path.join(root, slug, stamp)

    print(f"[run_vllm_scenario] Model slug: {slug}")
    print(f"[run_vllm_scenario] Run timestamp: {stamp}")
    print(f"[run_vllm_scenario] Run directory: {run_dir}")
    print("[run_vllm_scenario] Started a new run session.")
    print("[run_vllm_scenario] Run scenarios serially with: --timestamp --scenario <name>")
    return 0


def _build_llm(model_path: str, scenario: dict):
    from vllm import LLM

    # Prefix caching would serve repeated prompts from cache and hide prefill cost.
    # disable_log_stats must be passed explicitly, or per-request metrics are empty.
    engine_config = {
        "model": model_path,
        "dtype": "float16",
        "gpu_memory_utilization": scenario.get("gpu_memory_utilization", 0.85),
        "max_num_batched_tokens": scenario.get("max_num_batched_tokens", 512),
        "max_num_seqs": max(scenario.get("batch_sizes", [8]) or [8]),
        "max_model_len": scenario.get("max_model_len", 512),
        "enforce_eager": True,
        "enable_prefix_caching": False,
        "disable_log_stats": False,
    }
    return LLM(**engine_config), engine_config


def main():
    parser = argparse.ArgumentParser(
        description="Run the vLLM scenarios (vllm_batch_sweep, vllm_prompt_sweep).",
    )
    parser.add_argument("--scenario", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--system-metrics-log", default=None)
    parser.add_argument("--timestamp", action="store_true")
    parser.add_argument("--new-run", action="store_true")
    parser.add_argument("--no-system-metrics", action="store_true")
    parser.add_argument("--system-metrics-interval-sec", type=float, default=None)
    parser.add_argument(
        "--device-name", default=DEFAULT_DEVICE_NAME,
        help=f"Device slug for the results/ path (default: {DEFAULT_DEVICE_NAME}).",
    )
    parser.add_argument(
        "--power-source", default="ac", choices=["ac", "battery"],
        help="Expected power source, checked before the run starts (default: ac).",
    )
    parser.add_argument(
        "--skip-power-check", action="store_true",
        help="Do not check --power-source against the actual power state.",
    )
    args = parser.parse_args()

    if not args.skip_power_check:
        try:
            check_power_source(args.power_source)
        except PowerSourceMismatch as exc:
            parser.error(str(exc))
    else:
        print(f"[run_vllm_scenario] Power-source check skipped "
              f"(--skip-power-check) - trusting --power-source="
              f"{args.power_source!r} as given.")

    device_slug = model_slug(args.device_name)
    root = results_root(device_slug, ENGINE, args.power_source)

    if args.timestamp and args.scenario is None:
        return _init_run_session(args.model_name, args.config, root)

    if args.scenario is None:
        parser.error("--scenario is required unless using --timestamp alone to init a run session.")

    default_model_name = _default_model_from_config(args.config)
    scenario = get_scenario(args.scenario, args.config)
    scenario_type = scenario["type"]
    model_name = _resolve_model_name(scenario, args.model_name, default_model_name)
    scenario["model_name"] = model_name
    slug = model_slug(model_name)

    if args.output is not None:
        output = args.output
    elif args.timestamp:
        run_stamp = resolve_run_timestamp(root, slug, new_run=args.new_run)
        output = output_path(root, args.scenario, slug, run_stamp)
        print(f"[run_vllm_scenario] Run timestamp: {run_stamp}")
    else:
        output = os.path.join(root, slug, f"{args.scenario}.csv")

    output_dir = os.path.dirname(output) or "."
    if args.system_metrics_log is not None:
        system_metrics_log = args.system_metrics_log
    else:
        system_metrics_log = os.path.join(output_dir, f"{args.scenario}_sys.csv")

    print(f"[run_vllm_scenario] Scenario={args.scenario} type={scenario_type}")
    print(f"[run_vllm_scenario] Device slug={device_slug} engine={ENGINE} power_source={args.power_source}")
    print(f"[run_vllm_scenario] Model={model_name}")
    print(f"[run_vllm_scenario] Output CSV: {output}")
    print(f"[run_vllm_scenario] System metrics: {system_metrics_log}")

    os.makedirs(output_dir, exist_ok=True)
    write_run_metadata(output, scenario)
    update_run_metadata(output, {"engine": "vllm"})

    stop_event = thread = None
    if not args.no_system_metrics:
        os.makedirs(os.path.dirname(system_metrics_log) or ".", exist_ok=True)
        stop_event, thread, backend_info = start_background_monitor(
            log_path=system_metrics_log,
            interval_sec=args.system_metrics_interval_sec,
        )
        update_run_metadata(output, {"system_metrics_backend": backend_info})

    try:
        import vllm
        from transformers import AutoTokenizer

        llm, engine_config = _build_llm(model_name, scenario)
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        update_run_metadata(output, {
            "vllm_version": vllm.__version__,
            "vllm_engine_config": engine_config,
            "vllm_tokenization_kwargs": dict(TOKENIZATION_KWARGS),
        })

        if scenario_type == "vllm_batch_sweep":
            run_vllm_batch_sweep(llm, tokenizer, scenario, output)
        elif scenario_type == "vllm_prompt_length_sweep":
            run_vllm_prompt_length_sweep(llm, tokenizer, scenario, output)
        else:
            raise ValueError(f"Unsupported scenario type for run_vllm_scenario.py: {scenario_type}")

    finally:
        if stop_event is not None:
            stop_event.set()
        if thread is not None:
            thread.join(timeout=2.0)


if __name__ == "__main__":
    raise SystemExit(main())
