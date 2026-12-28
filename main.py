"""Run one benchmark scenario with the Hugging Face transformers loop."""

import argparse
import os

from src.model_loader import load_model_and_tokenizer, describe_model
from src.metrics_logger import start_background_monitor
from src.power_check import check_power_source, PowerSourceMismatch
from src.run_session import model_slug, resolve_run_timestamp, create_run_session, output_path, results_root
from src.scenarios import get_scenario, load_scenarios
from src.serving_runner import (
    run_prompt_length_sweep,
    run_decode_length_sweep,
    run_batch_sweep,
    run_mode_sweep,
    write_run_metadata,
    update_run_metadata,
)

DEFAULT_DEVICE_NAME = "laptop"
ENGINE = "transformers"



def _resolve_model_name(
    scenario: dict,
    model_name_arg: str | None,
    default_model_name: str,
) -> str:
    """Prefer a local copy under /opt/ai/models, otherwise treat the name as a Hub ID."""
    model_name = model_name_arg or scenario.get("model_name", default_model_name)

    local_path_candidate = os.path.expanduser(os.path.join("/opt/ai/models", model_name))
    if os.path.isdir(local_path_candidate):
        print(f"[main] Found local model at '{local_path_candidate}', using it.")
        return local_path_candidate

    print(f"[main] No local model found. Assuming '{model_name}' is a Hub ID.")
    return model_name


def _default_model_from_config(config_path: str | None) -> str:
    scenarios = load_scenarios(config_path)
    return scenarios.get("default_model_name", "TinyLlama-1.1B-Chat-v1.0")


def _init_run_session(model_name: str, config_path: str | None, root: str) -> int:
    if not model_name:
        model_name = _default_model_from_config(config_path)
    model_name = _resolve_model_name({"model_name": model_name}, None, model_name)
    slug = model_slug(model_name)
    stamp = create_run_session(root, slug)
    run_dir = os.path.join(root, slug, stamp)

    print(f"[main] Model slug: {slug}")
    print(f"[main] Run timestamp: {stamp}")
    print(f"[main] Run directory: {run_dir}")
    print("[main] Started a new run session.")
    print("[main] Run scenarios serially with: --timestamp --scenario <name>")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark LLM prefill/decode. Use --timestamp alone to start "
                    "a shared run session; then run scenarios one at a time with "
                    "--timestamp --scenario <name> so all CSVs land in the same "
                    "results/<device>/transformers/<power_source>/<model_slug>/"
                    "<YYYYMMDD-HHMMSS>/ directory.",
    )
    parser.add_argument(
        "--scenario",
        default=None,
        help="Scenario name from scenarios.yaml. Omit when using --timestamp alone "
             "to start a new shared run session.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to CSV output. If omitted, derived as "
             "results/<device>/transformers/<power_source>/<model_slug>/<scenario>.csv "
             "or, with --timestamp, .../<model_slug>/<run_timestamp>/<scenario>.csv.",
    )
    parser.add_argument("--config", default=None, help="Optional path to scenarios.yaml")
    parser.add_argument(
        "--model-name",
        default=None,
        help="Model name or Hub ID. Used when starting a run session without "
             "--scenario (defaults to the first scenario in scenarios.yaml).",
    )
    parser.add_argument(
        "--device-name",
        default=DEFAULT_DEVICE_NAME,
        help=f"Device name used in the results/ path (default: {DEFAULT_DEVICE_NAME}).",
    )
    parser.add_argument(
        "--power-source",
        default="ac",
        choices=["ac", "battery"],
        help="Expected power source, checked before the run starts and used "
             "in the results/ path (default: ac).",
    )
    parser.add_argument(
        "--skip-power-check",
        action="store_true",
        help="Do not check --power-source against the actual power state.",
    )
    parser.add_argument(
        "--system-metrics-log",
        default=None,
        help="Path to system metrics CSV. Defaults to <output_dir>/<scenario>_sys.csv.",
    )
    parser.add_argument(
        "--timestamp",
        action="store_true",
        help="Use a shared timestamped run directory per model. Run alone to start "
             "a session; combine with --scenario to write into that session.",
    )
    parser.add_argument(
        "--new-run",
        action="store_true",
        help="With --timestamp, start a fresh run session instead of reusing the "
             "active one.",
    )
    parser.add_argument("--no-system-metrics", action="store_true")
    parser.add_argument(
        "--system-metrics-interval-sec",
        type=float,
        default=None,
        help="Background CPU/GPU sampling interval in seconds (default: 0.2 "
             "with NVML, at least 1.0 with nvidia-smi).",
    )
    parser.add_argument(
        "--per-step-gpu-metrics",
        action="store_true",
        help="Record an NVML reading after every decode step to "
             "<scenario>_steps_gpu.csv.",
    )
    args = parser.parse_args()

    if not args.skip_power_check:
        try:
            check_power_source(args.power_source)
        except PowerSourceMismatch as exc:
            parser.error(str(exc))
    else:
        print(f"[main] Power-source check skipped (--skip-power-check) - "
              f"trusting --power-source={args.power_source!r} as given.")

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

    per_step_gpu_metrics = args.per_step_gpu_metrics or bool(scenario.get("per_step_gpu_metrics", False))
    scenario["per_step_gpu_metrics"] = per_step_gpu_metrics

    device = scenario.get("device", "cuda")
    quantization = scenario.get("quantization", "fp16")
    slug = model_slug(model_name)

    if args.output is not None:
        output = args.output
    elif args.timestamp:
        run_stamp = resolve_run_timestamp(root, slug, new_run=args.new_run)
        output = output_path(root, args.scenario, slug, run_stamp)
        print(f"[main] Run timestamp: {run_stamp}")
    else:
        output = os.path.join(root, slug, f"{args.scenario}.csv")

    output_dir = os.path.dirname(output) or "."
    if args.system_metrics_log is not None:
        system_metrics_log = args.system_metrics_log
    else:
        system_metrics_log = os.path.join(output_dir, f"{args.scenario}_sys.csv")

    print(f"[main] Scenario={args.scenario} type={scenario_type}")
    if args.output is not None:
        print("[main] Device slug/engine/power_source: not applicable (--output given explicitly)")
    else:
        print(f"[main] Device slug={device_slug} engine={ENGINE} power_source={args.power_source}")
    print(f"[main] Model={model_name} device={device} quantization={quantization}")
    print(f"[main] Output CSV: {output}")
    print(f"[main] System metrics: {system_metrics_log}")

    os.makedirs(output_dir, exist_ok=True)
    write_run_metadata(output, scenario)

    stop_event = thread = None
    if not args.no_system_metrics:
        os.makedirs(os.path.dirname(system_metrics_log) or ".", exist_ok=True)
        stop_event, thread, backend_info = start_background_monitor(
            log_path=system_metrics_log,
            interval_sec=args.system_metrics_interval_sec,
        )
        update_run_metadata(output, {"system_metrics_backend": backend_info})

    try:
        if scenario_type == "prompt_length_sweep":
            model, tokenizer = load_model_and_tokenizer(
                model_name=model_name,
                device=device,
                quantization=quantization,
            )
            update_run_metadata(output, {"model_info": describe_model(model)})
            run_prompt_length_sweep(model, tokenizer, scenario, output, device)

        elif scenario_type == "decode_length_sweep":
            model, tokenizer = load_model_and_tokenizer(
                model_name=model_name,
                device=device,
                quantization=quantization,
            )
            update_run_metadata(output, {"model_info": describe_model(model)})
            run_decode_length_sweep(model, tokenizer, scenario, output, device)

        elif scenario_type == "batch_sweep":
            model, tokenizer = load_model_and_tokenizer(
                model_name=model_name,
                device=device,
                quantization=quantization,
            )
            update_run_metadata(output, {"model_info": describe_model(model)})
            run_batch_sweep(model, tokenizer, scenario, output, device)

        elif scenario_type == "mode_sweep":
            run_mode_sweep(scenario, output)

        else:
            raise ValueError(f"Unsupported scenario type: {scenario_type}")

    finally:
        if stop_event is not None:
            stop_event.set()
        if thread is not None:
            thread.join(timeout=2.0)


if __name__ == "__main__":
    raise SystemExit(main())
