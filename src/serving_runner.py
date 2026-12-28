from typing import List, Dict, Any, Optional, Tuple
from contextlib import ExitStack
import csv
import gc
import inspect
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

from src import gpu_sampler
from src.model_loader import load_model_and_tokenizer, describe_model
from src.prompts import build_prompt_for_scenario, build_distinct_prompts_for_scenario
from src.scenarios import with_sentinel
import torch
import psutil
from transformers.cache_utils import DynamicCache


# MPS has no peak-memory counter, so the peak is sampled at every sync point.
_mps_peak_allocated_bytes = 0
_mps_peak_reserved_bytes = 0


def _maybe_sync(device: str):
    """Wait for the device, so wall-clock timings cover the actual work."""
    global _mps_peak_allocated_bytes, _mps_peak_reserved_bytes
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device.startswith("mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()
        cur_alloc = torch.mps.current_allocated_memory()
        cur_reserved = torch.mps.driver_allocated_memory()
        if cur_alloc > _mps_peak_allocated_bytes:
            _mps_peak_allocated_bytes = cur_alloc
        if cur_reserved > _mps_peak_reserved_bytes:
            _mps_peak_reserved_bytes = cur_reserved


def _to_cache(past_key_values):
    if isinstance(past_key_values, tuple):
        return DynamicCache.from_legacy_cache(past_key_values)
    return past_key_values


def _maybe_reset_peak_memory(device: str):
    global _mps_peak_allocated_bytes, _mps_peak_reserved_bytes
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    elif device.startswith("mps") and torch.backends.mps.is_available():
        _mps_peak_allocated_bytes = torch.mps.current_allocated_memory()
        _mps_peak_reserved_bytes = torch.mps.driver_allocated_memory()


def _peak_memory_snapshot_mb(device: str) -> Dict[str, float]:
    if device.startswith("cuda") and torch.cuda.is_available():
        return {
            "peak_gpu_mem_allocated_mb": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
            "peak_gpu_mem_reserved_mb": torch.cuda.max_memory_reserved(device) / (1024 ** 2),
        }
    if device.startswith("mps") and torch.backends.mps.is_available():
        return {
            "peak_gpu_mem_allocated_mb": _mps_peak_allocated_bytes / (1024 ** 2),
            "peak_gpu_mem_reserved_mb": _mps_peak_reserved_bytes / (1024 ** 2),
        }
    return {"peak_gpu_mem_allocated_mb": 0.0, "peak_gpu_mem_reserved_mb": 0.0}


def _supports_num_logits_to_keep(model) -> bool:
    return "num_logits_to_keep" in inspect.signature(model.forward).parameters


def run_single_batch(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int,
    device: str,
    scenario_name: str,
    config_id: str,
    record_gpu_metrics: bool = False,
    gpu_index: int = 0,
) -> Dict[str, Any]:
    """Run one batch and time prefill and every decode step separately."""
    batch_size = len(prompts)
    assert batch_size >= 1

    gpu_handle = None
    if record_gpu_metrics:
        if not gpu_sampler.acquire():
            raise RuntimeError(
                f"record_gpu_metrics=True but NVML is unavailable: {gpu_sampler.unavailable_reason()}"
            )
        gpu_handle = gpu_sampler.get_handle(gpu_index)

    try:
        return _run_single_batch_inner(
            model, tokenizer, prompts, max_new_tokens, device, scenario_name, config_id,
            record_gpu_metrics=record_gpu_metrics, gpu_handle=gpu_handle,
        )
    finally:
        if record_gpu_metrics:
            gpu_sampler.release()


def _run_single_batch_inner(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int,
    device: str,
    scenario_name: str,
    config_id: str,
    record_gpu_metrics: bool,
    gpu_handle,
) -> Dict[str, Any]:
    batch_size = len(prompts)

    _maybe_reset_peak_memory(device)

    # client_ttft_ms counts from here, so it includes tokenization.
    c0 = time.perf_counter()
    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        add_special_tokens=False,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    prompt_tokens_per_seq = attention_mask.sum(dim=1)
    n_prompt_tokens_total = int(prompt_tokens_per_seq.sum().item())
    n_prompt_tokens_mean = float(prompt_tokens_per_seq.float().mean().item())

    prefill_kwargs = dict(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    # Only the last position is sampled; skip logits for the rest of the prompt.
    if _supports_num_logits_to_keep(model):
        prefill_kwargs["num_logits_to_keep"] = 1

    model.eval()
    with torch.no_grad():
        _maybe_sync(device)
        wall_start_ts = time.time()
        t0 = time.perf_counter()
        outputs = model(**prefill_kwargs)
        _maybe_sync(device)
        t1 = time.perf_counter()
        prefill_time_s = t1 - t0

        past_key_values = _to_cache(outputs.past_key_values)
        next_tokens = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        _maybe_sync(device)
        client_ttft_s = time.perf_counter() - c0

        step_times_s: List[float] = []
        generated_tokens_list = []
        step_gpu_util: List[Optional[float]] = []
        step_gpu_power_w: List[Optional[float]] = []
        step_gpu_mem_mib: List[Optional[float]] = []
        step_nvml_overhead_ms: List[float] = []

        for step in range(max_new_tokens):
            attention_mask = torch.cat(
                [attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))],
                dim=-1,
            )
            _maybe_sync(device)
            d0 = time.perf_counter()
            outputs = model(
                input_ids=next_tokens,
                attention_mask=attention_mask,
                use_cache=True,
                past_key_values=past_key_values,
            )
            _maybe_sync(device)
            d1 = time.perf_counter()

            step_times_s.append(d1 - d0)
            past_key_values = _to_cache(outputs.past_key_values)
            next_tokens = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated_tokens_list.append(next_tokens)

            if record_gpu_metrics and device.startswith("cuda"):
                nvml_t0 = time.perf_counter()
                snap = gpu_sampler.query(gpu_handle, include_temp=False)
                nvml_t1 = time.perf_counter()
                step_gpu_util.append(snap.gpu_util if snap else None)
                step_gpu_power_w.append(snap.gpu_power_w if snap else None)
                step_gpu_mem_mib.append(snap.gpu_mem_used_mib if snap else None)
                step_nvml_overhead_ms.append((nvml_t1 - nvml_t0) * 1000.0)
            else:
                step_gpu_util.append(None)
                step_gpu_power_w.append(None)
                step_gpu_mem_mib.append(None)
                step_nvml_overhead_ms.append(0.0)

        decode_time_s = sum(step_times_s)

        if generated_tokens_list:
            generated_ids = torch.cat(generated_tokens_list, dim=1)
        else:
            generated_ids = torch.empty(
                batch_size, 0, dtype=torch.long, device=device
            )
        wall_end_ts = time.time()

    peak_mem = _peak_memory_snapshot_mb(device)

    n_generated_tokens_total = generated_ids.numel()
    n_generated_tokens_per_seq = generated_ids.shape[1] if batch_size > 0 else 0

    prefill_tps = (
        n_prompt_tokens_total / prefill_time_s if prefill_time_s > 0 else 0.0
    )
    decode_tps = (
        n_generated_tokens_total / decode_time_s if decode_time_s > 0 else 0.0
    )

    # The first token comes from the prefill logits; decode steps produce the rest.
    ttft_s = prefill_time_s
    tpot_s = decode_time_s / n_generated_tokens_per_seq if n_generated_tokens_per_seq > 0 else 0.0

    return {
        "scenario": scenario_name,
        "config_id": config_id,
        "batch_size": batch_size,
        "n_prompt_tokens_total": n_prompt_tokens_total,
        "n_prompt_tokens_mean": n_prompt_tokens_mean,
        "n_generated_tokens_total": n_generated_tokens_total,
        "n_generated_tokens_per_seq": n_generated_tokens_per_seq,
        "prefill_time_ms": prefill_time_s * 1000.0,
        "decode_time_ms": decode_time_s * 1000.0,
        "total_time_ms": (prefill_time_s + decode_time_s) * 1000.0,
        "prefill_toks_per_sec": prefill_tps,
        "decode_toks_per_sec": decode_tps,
        "ttft_ms": ttft_s * 1000.0,
        "client_ttft_ms": client_ttft_s * 1000.0,
        "tpot_ms": tpot_s * 1000.0,
        "wall_start_ts": wall_start_ts,
        "wall_end_ts": wall_end_ts,
        "peak_gpu_mem_allocated_mb": peak_mem["peak_gpu_mem_allocated_mb"],
        "peak_gpu_mem_reserved_mb": peak_mem["peak_gpu_mem_reserved_mb"],
        "step_times_ms": [t * 1000.0 for t in step_times_s],
        "step_gpu_util": step_gpu_util,
        "step_gpu_power_w": step_gpu_power_w,
        "step_gpu_mem_mib": step_gpu_mem_mib,
        "step_nvml_overhead_ms": step_nvml_overhead_ms,
        "prompt_example": prompts[0][:200],
    }


def _warmup(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int,
    device: str,
    n_warmup: int,
):
    for i in range(max(0, n_warmup)):
        run_single_batch(
            model, tokenizer, prompts,
            max_new_tokens=max_new_tokens,
            device=device,
            scenario_name="warmup",
            config_id=f"warmup_{i}",
        )


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
        )
        return out.strip()
    except Exception:
        return "unknown"


def write_run_metadata(outfile: str, scenario: Dict[str, Any]) -> str:
    """Write <scenario>_meta.json with the environment and scenario config."""
    meta_path = os.path.splitext(outfile)[0] + "_meta.json"
    os.makedirs(os.path.dirname(meta_path) or ".", exist_ok=True)

    gpu_names = []
    if torch.cuda.is_available():
        gpu_names = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": (
            torch.backends.cudnn.version() if torch.cuda.is_available() else None
        ),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_names": gpu_names,
        "mps_available": torch.backends.mps.is_available(),
        "mps_built": torch.backends.mps.is_built(),
        "scenario": scenario,
    }

    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"[serving_runner] Wrote run metadata to {meta_path}")
    return meta_path


def update_run_metadata(outfile: str, updates: Dict[str, Any]) -> str:
    meta_path = os.path.splitext(outfile)[0] + "_meta.json"
    metadata: Dict[str, Any] = {}
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r") as f:
                metadata = json.load(f)
        except (json.JSONDecodeError, OSError):
            metadata = {}
    metadata.update(updates)
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    return meta_path


def _memory_after_load(device: str) -> Dict[str, float]:
    proc = psutil.Process()
    cpu_mem_mb = proc.memory_info().rss / (1024 ** 2)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        gpu_mem_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    elif device.startswith("mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()
        gpu_mem_mb = torch.mps.current_allocated_memory() / (1024 ** 2)
    else:
        gpu_mem_mb = 0.0
    return {
        "gpu_mem_after_load_mb": gpu_mem_mb,
        "cpu_mem_after_load_mb": cpu_mem_mb,
    }


def _check_prompt_length_fits_context(model, requested_tokens: int, scenario_name: str) -> None:
    max_context = getattr(model.config, "max_position_embeddings", None)
    if max_context is not None and requested_tokens > max_context:
        raise ValueError(
            f"{scenario_name}: requested prompt length {requested_tokens} "
            f"exceeds this model's max_position_embeddings={max_context} - "
            f"lower the scenario's prompt length(s) or point it at a "
            f"longer-context model instead."
        )


def _steps_sidecar_path(outfile: str, gpu: bool = False) -> str:
    suffix = "_steps_gpu.csv" if gpu else "_steps.csv"
    return os.path.splitext(outfile)[0] + suffix


def _write_step_timings(writer: "csv.writer", config_id: str, step_times_ms: List[float]) -> None:
    for step_idx, t in enumerate(step_times_ms):
        writer.writerow([config_id, step_idx, t])


def _write_step_timings_gpu(
    writer: "csv.writer",
    config_id: str,
    step_times_ms: List[float],
    step_gpu_util: List[Optional[float]],
    step_gpu_power_w: List[Optional[float]],
    step_gpu_mem_mib: List[Optional[float]],
    step_nvml_overhead_ms: List[float],
) -> None:
    for step_idx, t in enumerate(step_times_ms):
        writer.writerow([
            config_id, step_idx, t,
            step_gpu_util[step_idx], step_gpu_power_w[step_idx], step_gpu_mem_mib[step_idx],
            step_nvml_overhead_ms[step_idx],
        ])


def _open_result_writers(
    outfile: str,
    per_step_gpu_metrics: bool,
    stack: ExitStack,
) -> Tuple["csv.writer", "csv.writer", Optional["csv.writer"]]:
    f = stack.enter_context(open(outfile, "w", newline=""))
    fs = stack.enter_context(open(_steps_sidecar_path(outfile), "w", newline=""))
    writer = csv.writer(f)
    steps_writer = csv.writer(fs)
    steps_writer.writerow(["config_id", "step_idx", "step_time_ms"])

    gpu_steps_writer = None
    if per_step_gpu_metrics:
        fs_gpu = stack.enter_context(open(_steps_sidecar_path(outfile, gpu=True), "w", newline=""))
        gpu_steps_writer = csv.writer(fs_gpu)
        gpu_steps_writer.writerow([
            "config_id", "step_idx", "step_time_ms",
            "gpu_util_percent", "gpu_power_W", "gpu_mem_used_MiB", "nvml_read_overhead_ms",
        ])
    return writer, steps_writer, gpu_steps_writer


def _write_steps(
    steps_writer: "csv.writer",
    gpu_steps_writer: Optional["csv.writer"],
    config_id: str,
    metrics: Dict[str, Any],
) -> None:
    _write_step_timings(steps_writer, config_id, metrics["step_times_ms"])
    if gpu_steps_writer is not None:
        _write_step_timings_gpu(
            gpu_steps_writer, config_id, metrics["step_times_ms"],
            metrics["step_gpu_util"], metrics["step_gpu_power_w"],
            metrics["step_gpu_mem_mib"], metrics["step_nvml_overhead_ms"],
        )


def run_prompt_length_sweep(
    model,
    tokenizer,
    scenario: Dict[str, Any],
    outfile: str,
    device: str,
):
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    prompt_lengths = scenario["prompt_lengths"]
    max_new_tokens = scenario["max_new_tokens"]
    runs_per = scenario.get("runs_per_config", 5)
    warmup_runs = scenario.get("warmup_runs", 3)
    sentinel_repeat = scenario.get("sentinel_repeat", False)
    per_step_gpu_metrics = scenario.get("per_step_gpu_metrics", False)

    _check_prompt_length_fits_context(model, max(prompt_lengths), "prompt_length_sweep")

    update_run_metadata(outfile, {"model_load_memory": _memory_after_load(device)})

    with ExitStack() as stack:
        writer, steps_writer, gpu_steps_writer = _open_result_writers(outfile, per_step_gpu_metrics, stack)
        writer.writerow([
            "scenario", "config_id", "batch_size",
            "prompt_length_target", "max_new_tokens",
            "n_prompt_tokens_total", "n_prompt_tokens_mean",
            "n_generated_tokens_total", "n_generated_tokens_per_seq",
            "prefill_time_ms", "decode_time_ms", "total_time_ms",
            "prefill_toks_per_sec", "decode_toks_per_sec",
            "ttft_ms", "tpot_ms",
            "peak_gpu_mem_allocated_MB", "peak_gpu_mem_reserved_MB",
            "wall_start_ts", "wall_end_ts", "is_sentinel",
            "prompt_example",
        ])

        for pl, is_sentinel in with_sentinel(prompt_lengths, sentinel_repeat):
            prompt = build_prompt_for_scenario(scenario, pl, tokenizer, seed=pl)
            _warmup(model, tokenizer, [prompt], max_new_tokens, device, warmup_runs)
            suffix = "_sentinel" if is_sentinel else ""
            for run_idx in range(runs_per):
                config_id = f"promptlen={pl}{suffix}_run={run_idx}"
                metrics = run_single_batch(
                    model, tokenizer, [prompt],
                    max_new_tokens=max_new_tokens,
                    device=device,
                    scenario_name="prompt_length_sweep",
                    config_id=config_id,
                    record_gpu_metrics=per_step_gpu_metrics,
                )
                _write_steps(steps_writer, gpu_steps_writer, config_id, metrics)
                writer.writerow([
                    metrics["scenario"], metrics["config_id"], metrics["batch_size"],
                    pl, max_new_tokens,
                    metrics["n_prompt_tokens_total"],
                    metrics["n_prompt_tokens_mean"],
                    metrics["n_generated_tokens_total"],
                    metrics["n_generated_tokens_per_seq"],
                    metrics["prefill_time_ms"],
                    metrics["decode_time_ms"],
                    metrics["total_time_ms"],
                    metrics["prefill_toks_per_sec"],
                    metrics["decode_toks_per_sec"],
                    metrics["ttft_ms"],
                    metrics["tpot_ms"],
                    metrics["peak_gpu_mem_allocated_mb"],
                    metrics["peak_gpu_mem_reserved_mb"],
                    metrics["wall_start_ts"],
                    metrics["wall_end_ts"],
                    is_sentinel,
                    metrics["prompt_example"],
                ])


def run_decode_length_sweep(
    model,
    tokenizer,
    scenario: Dict[str, Any],
    outfile: str,
    device: str,
):
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    prompt_length = scenario["prompt_length"]
    max_list = scenario["max_new_tokens_list"]
    runs_per = scenario.get("runs_per_config", 5)
    warmup_runs = scenario.get("warmup_runs", 3)
    sentinel_repeat = scenario.get("sentinel_repeat", False)
    per_step_gpu_metrics = scenario.get("per_step_gpu_metrics", False)

    _check_prompt_length_fits_context(model, prompt_length, "decode_length_sweep")

    prompt = build_prompt_for_scenario(scenario, prompt_length, tokenizer, seed=prompt_length)

    update_run_metadata(outfile, {"model_load_memory": _memory_after_load(device)})

    with ExitStack() as stack:
        writer, steps_writer, gpu_steps_writer = _open_result_writers(outfile, per_step_gpu_metrics, stack)
        writer.writerow([
            "scenario", "config_id", "batch_size",
            "prompt_length_target", "max_new_tokens",
            "n_prompt_tokens_total", "n_prompt_tokens_mean",
            "n_generated_tokens_total", "n_generated_tokens_per_seq",
            "prefill_time_ms", "decode_time_ms", "total_time_ms",
            "prefill_toks_per_sec", "decode_toks_per_sec",
            "ttft_ms", "tpot_ms",
            "peak_gpu_mem_allocated_MB", "peak_gpu_mem_reserved_MB",
            "wall_start_ts", "wall_end_ts", "is_sentinel",
            "prompt_example",
        ])

        for mn, is_sentinel in with_sentinel(max_list, sentinel_repeat):
            _warmup(model, tokenizer, [prompt], mn, device, warmup_runs)
            suffix = "_sentinel" if is_sentinel else ""
            for run_idx in range(runs_per):
                config_id = f"maxtoks={mn}{suffix}_run={run_idx}"
                metrics = run_single_batch(
                    model, tokenizer, [prompt],
                    max_new_tokens=mn,
                    device=device,
                    scenario_name="decode_length_sweep",
                    config_id=config_id,
                    record_gpu_metrics=per_step_gpu_metrics,
                )
                _write_steps(steps_writer, gpu_steps_writer, config_id, metrics)
                writer.writerow([
                    metrics["scenario"], metrics["config_id"], metrics["batch_size"],
                    prompt_length, mn,
                    metrics["n_prompt_tokens_total"],
                    metrics["n_prompt_tokens_mean"],
                    metrics["n_generated_tokens_total"],
                    metrics["n_generated_tokens_per_seq"],
                    metrics["prefill_time_ms"],
                    metrics["decode_time_ms"],
                    metrics["total_time_ms"],
                    metrics["prefill_toks_per_sec"],
                    metrics["decode_toks_per_sec"],
                    metrics["ttft_ms"],
                    metrics["tpot_ms"],
                    metrics["peak_gpu_mem_allocated_mb"],
                    metrics["peak_gpu_mem_reserved_mb"],
                    metrics["wall_start_ts"],
                    metrics["wall_end_ts"],
                    is_sentinel,
                    metrics["prompt_example"],
                ])


def run_batch_sweep(
    model,
    tokenizer,
    scenario: Dict[str, Any],
    outfile: str,
    device: str,
):
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    prompt_length = scenario["prompt_length"]
    max_new_tokens = scenario["max_new_tokens"]
    batch_sizes = scenario["batch_sizes"]
    runs_per = scenario.get("runs_per_config", 5)
    warmup_runs = scenario.get("warmup_runs", 3)
    sentinel_repeat = scenario.get("sentinel_repeat", False)
    per_step_gpu_metrics = scenario.get("per_step_gpu_metrics", False)

    _check_prompt_length_fits_context(model, prompt_length, "batch_sweep")

    update_run_metadata(outfile, {"model_load_memory": _memory_after_load(device)})

    with ExitStack() as stack:
        writer, steps_writer, gpu_steps_writer = _open_result_writers(outfile, per_step_gpu_metrics, stack)
        writer.writerow([
            "scenario", "config_id", "batch_size",
            "prompt_length_target", "max_new_tokens",
            "n_prompt_tokens_total", "n_prompt_tokens_mean",
            "n_generated_tokens_total", "n_generated_tokens_per_seq",
            "prefill_time_ms", "decode_time_ms", "total_time_ms",
            "prefill_toks_per_sec", "decode_toks_per_sec",
            "ttft_ms", "tpot_ms",
            "peak_gpu_mem_allocated_MB", "peak_gpu_mem_reserved_MB",
            "wall_start_ts", "wall_end_ts", "is_sentinel",
            "prompt_example", "client_ttft_ms",
        ])

        for bs, is_sentinel in with_sentinel(batch_sizes, sentinel_repeat):
            prompts = build_distinct_prompts_for_scenario(
                scenario, bs, prompt_length, tokenizer, seed=bs,
            )
            _warmup(model, tokenizer, prompts, max_new_tokens, device, warmup_runs)
            suffix = "_sentinel" if is_sentinel else ""
            for run_idx in range(runs_per):
                config_id = f"batch={bs}{suffix}_run={run_idx}"
                metrics = run_single_batch(
                    model, tokenizer, prompts,
                    max_new_tokens=max_new_tokens,
                    device=device,
                    scenario_name="batch_sweep",
                    config_id=config_id,
                    record_gpu_metrics=per_step_gpu_metrics,
                )
                _write_steps(steps_writer, gpu_steps_writer, config_id, metrics)
                writer.writerow([
                    metrics["scenario"], metrics["config_id"], metrics["batch_size"],
                    prompt_length, max_new_tokens,
                    metrics["n_prompt_tokens_total"],
                    metrics["n_prompt_tokens_mean"],
                    metrics["n_generated_tokens_total"],
                    metrics["n_generated_tokens_per_seq"],
                    metrics["prefill_time_ms"],
                    metrics["decode_time_ms"],
                    metrics["total_time_ms"],
                    metrics["prefill_toks_per_sec"],
                    metrics["decode_toks_per_sec"],
                    metrics["ttft_ms"],
                    metrics["tpot_ms"],
                    metrics["peak_gpu_mem_allocated_mb"],
                    metrics["peak_gpu_mem_reserved_mb"],
                    metrics["wall_start_ts"],
                    metrics["wall_end_ts"],
                    is_sentinel,
                    metrics["prompt_example"],
                    metrics["client_ttft_ms"],
                ])


def run_mode_sweep(
    scenario: Dict[str, Any],
    outfile: str,
):
    """Run the same prompt under each device/precision mode."""
    os.makedirs(os.path.dirname(outfile), exist_ok=True)

    model_name = scenario.get("model_name", "TinyLlama-1.1B-Chat-v1.0")
    prompt_length = scenario["prompt_length"]
    max_new_tokens = scenario["max_new_tokens"]
    runs_per = scenario.get("runs_per_config", 5)
    warmup_runs = scenario.get("warmup_runs", 3)
    modes = scenario["modes"]
    sentinel_repeat = scenario.get("sentinel_repeat", False)
    per_step_gpu_metrics = scenario.get("per_step_gpu_metrics", False)

    with ExitStack() as stack:
        writer, steps_writer, gpu_steps_writer = _open_result_writers(outfile, per_step_gpu_metrics, stack)
        writer.writerow([
            "scenario", "mode_name", "config_id",
            "device", "quantization",
            "attn_implementation", "num_parameters", "torch_dtype",
            "num_attention_heads", "num_key_value_heads",
            "cpu_num_threads", "cpu_interop_threads",
            "batch_size",
            "prompt_length_target", "max_new_tokens",
            "n_prompt_tokens_total", "n_prompt_tokens_mean",
            "n_generated_tokens_total", "n_generated_tokens_per_seq",
            "prefill_time_ms", "decode_time_ms", "total_time_ms",
            "prefill_toks_per_sec", "decode_toks_per_sec",
            "ttft_ms", "tpot_ms",
            "gpu_mem_after_load_MB", "cpu_mem_after_load_MB",
            "peak_gpu_mem_allocated_MB", "peak_gpu_mem_reserved_MB",
            "wall_start_ts", "wall_end_ts", "is_sentinel",
            "prompt_example",
        ])

        failed_modes = []
        for mode, is_sentinel in with_sentinel(modes, sentinel_repeat):
            mode_name = mode["name"]
            device = mode.get("device", scenario.get("device", "cuda"))
            quantization = mode.get("quantization", scenario.get("quantization", "fp16"))
            suffix = "_sentinel" if is_sentinel else ""

            print(f"[mode_sweep] mode={mode_name}{suffix} device={device} quant={quantization}")

            model = tokenizer = None
            try:
                model, tokenizer = load_model_and_tokenizer(
                    model_name=model_name,
                    device=device,
                    quantization=quantization,
                    cpu_threads=mode.get("cpu_threads"),
                )

                mem = _memory_after_load(device)
                model_info = describe_model(model)

                _check_prompt_length_fits_context(model, prompt_length, "mode_sweep")

                prompt = build_prompt_for_scenario(scenario, prompt_length, tokenizer, seed=prompt_length)
                prompts = [prompt]

                _warmup(model, tokenizer, prompts, max_new_tokens, device, warmup_runs)

                for run_idx in range(runs_per):
                    config_id = f"{mode_name}{suffix}_run={run_idx}"
                    metrics = run_single_batch(
                        model=model,
                        tokenizer=tokenizer,
                        prompts=prompts,
                        max_new_tokens=max_new_tokens,
                        device=device,
                        scenario_name="mode_sweep",
                        config_id=config_id,
                        record_gpu_metrics=per_step_gpu_metrics,
                    )
                    _write_steps(steps_writer, gpu_steps_writer, config_id, metrics)

                    writer.writerow([
                        metrics["scenario"],
                        mode_name,
                        metrics["config_id"],
                        device,
                        quantization,
                        model_info["attn_implementation"],
                        model_info["num_parameters"],
                        model_info["torch_dtype"],
                        model_info["num_attention_heads"],
                        model_info["num_key_value_heads"],
                        model_info["cpu_num_threads"],
                        model_info["cpu_interop_threads"],
                        metrics["batch_size"],
                        prompt_length,
                        max_new_tokens,
                        metrics["n_prompt_tokens_total"],
                        metrics["n_prompt_tokens_mean"],
                        metrics["n_generated_tokens_total"],
                        metrics["n_generated_tokens_per_seq"],
                        metrics["prefill_time_ms"],
                        metrics["decode_time_ms"],
                        metrics["total_time_ms"],
                        metrics["prefill_toks_per_sec"],
                        metrics["decode_toks_per_sec"],
                        metrics["ttft_ms"],
                        metrics["tpot_ms"],
                        mem["gpu_mem_after_load_mb"],
                        mem["cpu_mem_after_load_mb"],
                        metrics["peak_gpu_mem_allocated_mb"],
                        metrics["peak_gpu_mem_reserved_mb"],
                        metrics["wall_start_ts"],
                        metrics["wall_end_ts"],
                        is_sentinel,
                        metrics["prompt_example"],
                    ])
            except torch.cuda.OutOfMemoryError as exc:
                # Keep going: the other modes may still fit.
                print(f"[mode_sweep] mode={mode_name}{suffix} ran out of GPU memory on "
                      f"this hardware (device={device}, quant={quantization}) - skipping "
                      f"this mode, no rows written for it: {exc}")
                failed_modes.append({
                    "mode_name": mode_name, "is_sentinel": is_sentinel,
                    "device": device, "quantization": quantization, "error": str(exc),
                })
            finally:
                if model is not None:
                    del model
                if tokenizer is not None:
                    del tokenizer
                if device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.synchronize()
                    gc.collect()
                    torch.cuda.empty_cache()

        if failed_modes:
            update_run_metadata(outfile, {"mode_sweep_failed_modes": failed_modes})
