#!/usr/bin/env python3
"""Benchmark GGUF models with llama.cpp on Android (Termux), macOS or Linux.

Standalone on purpose: it is copied to the device and needs only numpy and
llama-cpp-python.
"""

import argparse
import csv
import ctypes
import ctypes.util
import glob
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import llama_cpp as lc
from llama_cpp import Llama

_IS_MACOS = platform.system() == "Darwin"

DEFAULT_MODELS = [
    {"name": "TinyLlama-1.1B-Chat-v1.0", "gguf_filename": "tinyllama-1.1b-chat-q4_k_m.gguf", "prompt_key": "tinyllama"},
    {"name": "Qwen2.5-0.5B-Instruct", "gguf_filename": "qwen2.5-0.5b-instruct-q4_k_m.gguf", "prompt_key": "qwen05"},
    {"name": "Qwen2.5-1.5B-Instruct", "gguf_filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "prompt_key": "qwen15"},
]


def _slug(name: str) -> str:
    base = os.path.basename(os.path.normpath(name)) or name
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return slug or "unnamed"


def _new_run_dir(output_root: str, device_slug: str) -> str:
    base_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stamp = base_stamp
    suffix = 1
    while True:
        run_dir = os.path.join(output_root, device_slug, stamp)
        if not os.path.exists(run_dir):
            break
        suffix += 1
        stamp = f"{base_stamp}-{suffix}"
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def _read_proc_stat_cpu_line() -> Optional[List[int]]:
    try:
        with open("/proc/stat") as f:
            first = f.readline()
        parts = first.split()
        if not parts or parts[0] != "cpu":
            return None
        return [int(x) for x in parts[1:]]
    except Exception:
        return None


def _cpu_util_percent(prev: Optional[List[int]], cur: Optional[List[int]]) -> Optional[float]:
    if prev is None or cur is None or len(prev) < 4 or len(cur) < 4:
        return None
    prev_idle = prev[3] + (prev[4] if len(prev) > 4 else 0)
    cur_idle = cur[3] + (cur[4] if len(cur) > 4 else 0)
    prev_total = sum(prev)
    cur_total = sum(cur)
    d_total = cur_total - prev_total
    d_idle = cur_idle - prev_idle
    if d_total <= 0:
        return None
    return 100.0 * (1.0 - d_idle / d_total)


def _read_cpu_util_via_top() -> Optional[float]:
    """This process's CPU usage. Fallback for Android, where /proc/stat may be blocked."""
    try:
        pid = os.getpid()
        out = subprocess.run(
            ["top", "-bn1", "-p", str(pid)], capture_output=True, timeout=3, encoding="utf-8",
        )
        for line in out.stdout.splitlines():
            parts = line.split()
            if parts and parts[0] == str(pid):
                return float(parts[8])
        return None
    except Exception:
        return None


def _read_load_avg_1min() -> Optional[float]:
    try:
        return os.getloadavg()[0]
    except Exception:
        pass
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so")
        buf = (ctypes.c_double * 3)()
        if libc.getloadavg(buf, 3) == -1:
            return None
        return float(buf[0])
    except Exception:
        return None


def _read_meminfo_mib_percent() -> "tuple[Optional[float], Optional[float]]":
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                key, _, rest = line.partition(":")
                info[key.strip()] = int(rest.strip().split()[0])
        total_kb = info.get("MemTotal")
        avail_kb = info.get("MemAvailable")
        if total_kb is None or avail_kb is None:
            return None, None
        used_mib = (total_kb - avail_kb) / 1024.0
        percent = 100.0 * (1.0 - avail_kb / total_kb) if total_kb else None
        return used_mib, percent
    except Exception:
        return None, None


def _read_thermal_zones_c() -> "tuple[Optional[float], Optional[float]]":
    """Return (max over all zones, max over CPU zones)."""
    base = "/sys/class/thermal"
    all_temps: List[float] = []
    cpu_temps: List[float] = []
    try:
        zones = [d for d in os.listdir(base) if d.startswith("thermal_zone")]
    except Exception:
        return None, None
    for zone in zones:
        zpath = os.path.join(base, zone)
        try:
            with open(os.path.join(zpath, "temp")) as f:
                raw = float(f.read().strip())
        except Exception:
            continue
        temp_c = raw / 1000.0
        all_temps.append(temp_c)
        try:
            with open(os.path.join(zpath, "type")) as f:
                ztype = f.read().strip().lower()
            if "cpu" in ztype:
                cpu_temps.append(temp_c)
        except Exception:
            pass
    return (max(all_temps) if all_temps else None, max(cpu_temps) if cpu_temps else None)


def _read_cpu_freq_mhz() -> "tuple[Optional[float], Optional[float]]":
    freqs = []
    base = "/sys/devices/system/cpu"
    try:
        cores = [d for d in os.listdir(base) if re.match(r"cpu\d+$", d)]
    except Exception:
        return None, None
    for core in cores:
        path = os.path.join(base, core, "cpufreq", "scaling_cur_freq")
        try:
            with open(path) as f:
                khz = float(f.read().strip())
            freqs.append(khz / 1000.0)
        except Exception:
            continue
    if not freqs:
        return None, None
    return sum(freqs) / len(freqs), max(freqs)


def _read_battery_status_sysfs() -> "tuple[Optional[float], Optional[float], Optional[float], Optional[float]]":
    try:
        bases = sorted(glob.glob("/sys/class/power_supply/BAT*"))
        if not bases:
            return None, None, None, None
        base = bases[0]
    except Exception:
        return None, None, None, None

    def _read_num(fname: str, scale: float = 1.0) -> Optional[float]:
        try:
            with open(os.path.join(base, fname)) as f:
                return float(f.read().strip()) * scale
        except Exception:
            return None

    temp_c = _read_num("temp", scale=0.1)
    percent = _read_num("capacity")
    voltage_mv = _read_num("voltage_now", scale=0.001)
    current_ua = _read_num("current_now")
    if current_ua is None:
        power_uw = _read_num("power_now")
        voltage_uv = _read_num("voltage_now")
        if power_uw is not None and voltage_uv:
            current_ua = power_uw / voltage_uv * 1e6
    return temp_c, percent, voltage_mv, current_ua


def _read_battery_status() -> "tuple[Optional[float], Optional[float], Optional[float], Optional[float]]":
    """Return (temp_C, percent, voltage_mV, current_uA) from Termux:API or sysfs."""
    try:
        out = subprocess.run(
            ["termux-battery-status"], capture_output=True, timeout=2, encoding="utf-8",
        )
        data = json.loads(out.stdout)
        return (
            data.get("temperature"), data.get("percentage"),
            data.get("voltage"), data.get("current"),
        )
    except Exception:
        return _read_battery_status_sysfs()


def _self_rss_mib() -> Optional[float]:
    if _IS_MACOS:
        try:
            out = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(os.getpid())],
                capture_output=True, timeout=3, encoding="utf-8",
            ).stdout.strip()
            return float(out) / 1024.0 if out else None
        except Exception:
            return None
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return None


def _read_cpu_util_macos() -> Optional[float]:
    try:
        out = subprocess.run(
            ["top", "-l", "1", "-n", "0"], capture_output=True, timeout=5, encoding="utf-8",
        ).stdout
        m = re.search(r"CPU usage:\s*([\d.]+)%\s*user,\s*([\d.]+)%\s*sys", out)
        return float(m.group(1)) + float(m.group(2)) if m else None
    except Exception:
        return None


def _read_meminfo_mib_percent_macos() -> "tuple[Optional[float], Optional[float]]":
    try:
        total_bytes = int(subprocess.run(
            ["sysctl", "-n", "hw.memsize"], capture_output=True, timeout=3, encoding="utf-8",
        ).stdout.strip())
        out = subprocess.run(["vm_stat"], capture_output=True, timeout=3, encoding="utf-8").stdout
        page_size_m = re.search(r"page size of (\d+) bytes", out)
        free_m = re.search(r"Pages free:\s*(\d+)\.", out)
        if not page_size_m or not free_m:
            return None, None
        page_size = int(page_size_m.group(1))
        free_bytes = int(free_m.group(1)) * page_size
        used_bytes = total_bytes - free_bytes
        return used_bytes / (1024 ** 2), 100.0 * used_bytes / total_bytes
    except Exception:
        return None, None


def _read_powermetrics_macos(sample_ms: int = 200) -> Dict[str, Optional[float]]:
    """One powermetrics sample. Needs passwordless sudo for powermetrics."""
    result: Dict[str, Optional[float]] = {
        "cpu_power_W": None, "gpu_power_W": None, "combined_power_W": None,
        "cpu_freq_mhz_mean": None, "cpu_freq_mhz_max": None,
        "gpu_freq_mhz": None, "gpu_util_percent": None,
        "thermal_pressure": None, "battery_percent": None,
    }
    try:
        import plistlib
        out = subprocess.run(
            ["sudo", "-n", "powermetrics", "-n", "1", "-i", str(sample_ms),
             "--samplers", "cpu_power,gpu_power,thermal,battery", "--format", "plist"],
            capture_output=True, timeout=(sample_ms / 1000.0) + 5,
        ).stdout
        data = plistlib.loads(out.rstrip(b"\x00"))
        proc = data.get("processor", {})
        if proc.get("cpu_power") is not None:
            result["cpu_power_W"] = proc["cpu_power"] / 1000.0
        if proc.get("gpu_power") is not None:
            result["gpu_power_W"] = proc["gpu_power"] / 1000.0
        if proc.get("combined_power") is not None:
            result["combined_power_W"] = proc["combined_power"] / 1000.0
        cluster_freqs_hz = [c["freq_hz"] for c in proc.get("clusters", []) if c.get("freq_hz") is not None]
        if cluster_freqs_hz:
            mhz = [f / 1e6 for f in cluster_freqs_hz]
            result["cpu_freq_mhz_mean"] = sum(mhz) / len(mhz)
            result["cpu_freq_mhz_max"] = max(mhz)
        gpu = data.get("gpu", {})
        if gpu.get("freq_hz") is not None:
            result["gpu_freq_mhz"] = gpu["freq_hz"]  # reported in MHz despite the name
        if gpu.get("idle_ratio") is not None:
            result["gpu_util_percent"] = 100.0 * (1.0 - gpu["idle_ratio"])
        result["thermal_pressure"] = data.get("thermal_pressure")
        result["battery_percent"] = data.get("battery", {}).get("percent_charge")
    except Exception:
        pass
    return result


def start_background_monitor(log_path: str, interval_sec: float):
    """Log system metrics to a CSV. Values the device does not expose stay empty."""
    stop_event = threading.Event()

    def _loop_macos():
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp", "cpu_util_percent", "load_avg_1min", "ram_used_MiB", "ram_percent",
                "cpu_freq_mhz_mean", "cpu_freq_mhz_max",
                "cpu_power_W", "gpu_power_W", "combined_power_W",
                "gpu_freq_mhz", "gpu_util_percent",
                "thermal_pressure", "battery_percent",
            ])
            while not stop_event.is_set():
                ts = time.time()
                cpu_util = _read_cpu_util_macos()
                load_avg = _read_load_avg_1min()
                ram_used, ram_pct = _read_meminfo_mib_percent_macos()
                pm = _read_powermetrics_macos()
                try:
                    writer.writerow([
                        ts, cpu_util, load_avg, ram_used, ram_pct,
                        pm["cpu_freq_mhz_mean"], pm["cpu_freq_mhz_max"],
                        pm["cpu_power_W"], pm["gpu_power_W"], pm["combined_power_W"],
                        pm["gpu_freq_mhz"], pm["gpu_util_percent"],
                        pm["thermal_pressure"], pm["battery_percent"],
                    ])
                    f.flush()
                except Exception as exc:
                    print(f"[run_llamacpp_scenario] sys-metrics sample failed, skipping: {exc!r}")
                stop_event.wait(interval_sec)

    def _loop_android():
        prev_cpu = _read_proc_stat_cpu_line()
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp", "cpu_util_percent", "load_avg_1min", "ram_used_MiB", "ram_percent",
                "cpu_temp_C", "cpu_temp_cpu_zone_C", "battery_temp_C", "battery_percent",
                "battery_voltage_mV", "battery_current_uA",
                "cpu_freq_mhz_mean", "cpu_freq_mhz_max",
            ])
            while not stop_event.is_set():
                ts = time.time()
                cur_cpu = _read_proc_stat_cpu_line()
                cpu_util = _cpu_util_percent(prev_cpu, cur_cpu)
                prev_cpu = cur_cpu
                if cpu_util is None:
                    cpu_util = _read_cpu_util_via_top()
                load_avg = _read_load_avg_1min()
                ram_used, ram_pct = _read_meminfo_mib_percent()
                temp_all, temp_cpu = _read_thermal_zones_c()
                batt_temp, batt_pct, batt_mv, batt_ua = _read_battery_status()
                freq_mean, freq_max = _read_cpu_freq_mhz()
                try:
                    writer.writerow([
                        ts, cpu_util, load_avg, ram_used, ram_pct,
                        temp_all, temp_cpu, batt_temp, batt_pct, batt_mv, batt_ua,
                        freq_mean, freq_max,
                    ])
                    f.flush()
                except Exception as exc:
                    print(f"[run_llamacpp_scenario] sys-metrics sample failed, skipping: {exc!r}")
                stop_event.wait(interval_sec)

    thread = threading.Thread(target=_loop_macos if _IS_MACOS else _loop_android, daemon=True)
    thread.start()
    return stop_event, thread


def _getprop(prop: str) -> Optional[str]:
    try:
        out = subprocess.run(["getprop", prop], capture_output=True, timeout=2, encoding="utf-8")
        val = out.stdout.strip()
        return val or None
    except Exception:
        return None


def _cpuinfo_fields() -> "tuple[Optional[str], Optional[str]]":
    hardware = None
    features = None
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                key, _, val = line.partition(":")
                key = key.strip().lower()
                val = val.strip()
                if key in ("hardware", "model name") and hardware is None:
                    hardware = val
                if key == "features" and features is None:
                    features = val
    except Exception:
        pass
    return hardware, features


def _macos_device_fields() -> Dict[str, Optional[str]]:
    fields: Dict[str, Optional[str]] = {"mac_model": None, "macos_version": None, "chip": None}
    try:
        fields["mac_model"] = subprocess.run(
            ["sysctl", "-n", "hw.model"], capture_output=True, timeout=3, encoding="utf-8",
        ).stdout.strip() or None
    except Exception:
        pass
    try:
        fields["macos_version"] = subprocess.run(
            ["sw_vers", "-productVersion"], capture_output=True, timeout=3, encoding="utf-8",
        ).stdout.strip() or None
    except Exception:
        pass
    try:
        fields["chip"] = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, timeout=3, encoding="utf-8",
        ).stdout.strip() or None
    except Exception:
        pass
    return fields


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
        )
        return out.strip()
    except Exception:
        return "unknown"


def write_run_metadata(outfile: str, device_name: str, scenario: Dict[str, Any]) -> str:
    meta_path = os.path.splitext(outfile)[0] + "_meta.json"
    os.makedirs(os.path.dirname(meta_path) or ".", exist_ok=True)
    cpu_hardware, cpu_features = _cpuinfo_fields()
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "llama_cpp_version": getattr(lc, "__version__", "unknown"),
        "device_name": device_name,
        "cpu_hardware": cpu_hardware,
        "cpu_features": cpu_features,
        "n_cpus": os.cpu_count(),
        "android_release": _getprop("ro.build.version.release"),
        "android_sdk": _getprop("ro.build.version.sdk"),
        "soc_model": _getprop("ro.soc.model") or _getprop("ro.board.platform"),
        "device_model": _getprop("ro.product.model"),
        "scenario": scenario,
    }
    if _IS_MACOS:
        metadata.update(_macos_device_fields())
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"[run_llamacpp_scenario] Wrote run metadata to {meta_path}")
    return meta_path


# llama_get_logits_ith is used directly because Llama.eval_logits copies the whole
# vocabulary to a Python list on every access. llama_synchronize is needed on GPU
# backends, where llama_decode can return before the work is done.
def run_single_batch(llm: Llama, tokens: List[int], n_vocab: int, max_new_tokens: int) -> Dict[str, Any]:
    def last_logits():
        ptr = lc.llama_get_logits_ith(llm.ctx, -1)
        return np.ctypeslib.as_array(ptr, shape=(n_vocab,))

    n_prompt_tokens = len(tokens)
    wall_start_ts = time.time()

    llm.reset()
    t0 = time.perf_counter()
    llm.eval(tokens)
    lc.llama_synchronize(llm.ctx)
    t1 = time.perf_counter()
    prefill_time_s = t1 - t0

    next_token = int(np.argmax(last_logits()))

    step_times_s: List[float] = []
    for _ in range(max_new_tokens):
        d0 = time.perf_counter()
        llm.eval([next_token])
        lc.llama_synchronize(llm.ctx)
        d1 = time.perf_counter()
        step_times_s.append(d1 - d0)
        next_token = int(np.argmax(last_logits()))

    wall_end_ts = time.time()
    decode_time_s = sum(step_times_s)
    n_generated = len(step_times_s)

    prefill_tps = n_prompt_tokens / prefill_time_s if prefill_time_s > 0 else 0.0
    decode_tps = n_generated / decode_time_s if decode_time_s > 0 else 0.0
    ttft_s = prefill_time_s
    tpot_s = decode_time_s / n_generated if n_generated > 0 else 0.0

    return {
        "n_prompt_tokens_total": n_prompt_tokens,
        "n_generated_tokens_total": n_generated,
        "prefill_time_ms": prefill_time_s * 1000.0,
        "decode_time_ms": decode_time_s * 1000.0,
        "total_time_ms": (prefill_time_s + decode_time_s) * 1000.0,
        "prefill_toks_per_sec": prefill_tps,
        "decode_toks_per_sec": decode_tps,
        "ttft_ms": ttft_s * 1000.0,
        "tpot_ms": tpot_s * 1000.0,
        "wall_start_ts": wall_start_ts,
        "wall_end_ts": wall_end_ts,
        "step_times_ms": [t * 1000.0 for t in step_times_s],
        "cpu_mem_after_load_MB": _self_rss_mib(),
    }


RESULT_COLUMNS = [
    "scenario", "mode_name", "model_name", "config_id",
    "engine", "device", "quantization",
    "attn_implementation", "num_parameters", "torch_dtype",
    "num_attention_heads", "num_key_value_heads",
    "cpu_num_threads", "cpu_interop_threads",
    "batch_size", "n_gpu_layers", "n_ubatch",
    "prompt_length_target", "max_new_tokens", "n_ctx",
    "n_prompt_tokens_total", "n_prompt_tokens_mean",
    "n_generated_tokens_total", "n_generated_tokens_per_seq",
    "prefill_time_ms", "decode_time_ms", "total_time_ms",
    "prefill_toks_per_sec", "decode_toks_per_sec",
    "ttft_ms", "tpot_ms",
    "gpu_mem_after_load_MB", "cpu_mem_after_load_MB",
    "peak_gpu_mem_allocated_MB", "peak_gpu_mem_reserved_MB",
    "wall_start_ts", "wall_end_ts", "is_sentinel",
    "prompt_example",
]


def _row_from_metrics(model_cfg: Dict[str, Any], config_id: str, prompt_length: int,
                       max_new_tokens: int, n_ctx: int, n_threads: int, n_gpu_layers: int,
                       n_ubatch: Optional[int], prompt_text: str, m: Dict[str, Any],
                       gpu_backend_label: Optional[str] = None,
                       quantization: str = "Q4_K_M", is_sentinel: bool = False) -> List[Any]:
    values = {
        "scenario": "phone_mode_sweep",
        "mode_name": model_cfg["name"],
        "model_name": model_cfg["name"],
        "config_id": config_id,
        "engine": "llama.cpp",
        "device": "cpu" if n_gpu_layers == 0 else (
            gpu_backend_label or ("metal" if _IS_MACOS else "vulkan")
        ),
        "quantization": quantization,
        "attn_implementation": None,
        "num_parameters": None,
        "torch_dtype": None,
        "num_attention_heads": None,
        "num_key_value_heads": None,
        "cpu_num_threads": n_threads,
        "cpu_interop_threads": None,
        "batch_size": 1,
        "n_gpu_layers": n_gpu_layers,
        "n_ubatch": n_ubatch,
        "prompt_length_target": prompt_length,
        "max_new_tokens": max_new_tokens,
        "n_ctx": n_ctx,
        "n_prompt_tokens_total": m["n_prompt_tokens_total"],
        "n_prompt_tokens_mean": float(m["n_prompt_tokens_total"]),
        "n_generated_tokens_total": m["n_generated_tokens_total"],
        "n_generated_tokens_per_seq": m["n_generated_tokens_total"],
        "prefill_time_ms": m["prefill_time_ms"],
        "decode_time_ms": m["decode_time_ms"],
        "total_time_ms": m["total_time_ms"],
        "prefill_toks_per_sec": m["prefill_toks_per_sec"],
        "decode_toks_per_sec": m["decode_toks_per_sec"],
        "ttft_ms": m["ttft_ms"],
        "tpot_ms": m["tpot_ms"],
        "gpu_mem_after_load_MB": None,
        "cpu_mem_after_load_MB": m["cpu_mem_after_load_MB"],
        "peak_gpu_mem_allocated_MB": None,
        "peak_gpu_mem_reserved_MB": None,
        "wall_start_ts": m["wall_start_ts"],
        "wall_end_ts": m["wall_end_ts"],
        "is_sentinel": is_sentinel,
        "prompt_example": prompt_text[:200],
    }
    return [values[c] for c in RESULT_COLUMNS]


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark GGUF models with llama.cpp.",
    )
    parser.add_argument("--device-name", required=True, help="Device name used in the results path.")
    parser.add_argument("--models-dir", default=os.path.expanduser("~/models"))
    parser.add_argument("--prompts-file", default=os.path.expanduser("~/phone_prompts.json"),
                         help="JSON produced by scripts/generate_phone_prompts.py")
    parser.add_argument("--output-root", default="results",
                         help="Results land under <output-root>/<device-slug>/<auto-timestamp>/. "
                              "Ignored if --output-dir is given.")
    parser.add_argument("--output-dir", default=None,
                         help="Write results into this directory instead of a new timestamped one.")
    parser.add_argument("--prompt-length", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--runs-per-config", type=int, default=20)
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--n-ctx", type=int, default=1024)
    parser.add_argument("--n-threads", type=int, default=8)
    parser.add_argument("--n-gpu-layers", type=int, default=0,
                         help="Layers to offload to the GPU: 0 = CPU only (default), -1 = all.")
    parser.add_argument("--gpu-backend-label", type=str, default=None,
                         help="Value of the device column for GPU runs, e.g. cuda "
                              "(default: metal on macOS, vulkan elsewhere).")
    parser.add_argument("--n-ubatch", type=int, default=None,
                         help="llama.cpp physical batch size. Prefill speed on some Vulkan "
                              "devices depends strongly on it.")
    parser.add_argument("--quant", default="q4_k_m",
                         help="GGUF variant; replaces q4_k_m in the model filenames, e.g. f16.")
    parser.add_argument("--no-sentinel", action="store_true",
                         help="Do not repeat the first model at the end as a drift check.")
    parser.add_argument("--sys-interval-sec", type=float, default=1.0)
    parser.add_argument("--no-system-metrics", action="store_true")
    args = parser.parse_args()

    with open(args.prompts_file) as f:
        prompts = json.load(f)

    device_slug = _slug(args.device_name)
    if args.output_dir:
        run_dir = args.output_dir
        os.makedirs(run_dir, exist_ok=True)
    else:
        run_dir = _new_run_dir(args.output_root, device_slug)
    out_csv = os.path.join(run_dir, "phone_mode_sweep.csv")
    out_steps = os.path.join(run_dir, "phone_mode_sweep_steps.csv")
    out_sys = os.path.join(run_dir, "phone_mode_sweep_sys.csv")

    scenario_cfg = {
        "type": "llamacpp_mode_sweep",
        "device_name": args.device_name,
        "prompt_length": args.prompt_length,
        "max_new_tokens": args.max_new_tokens,
        "runs_per_config": args.runs_per_config,
        "warmup_runs": args.warmup_runs,
        "n_ctx": args.n_ctx,
        "n_threads": args.n_threads,
        "n_gpu_layers": args.n_gpu_layers,
        "n_ubatch": args.n_ubatch,
        "models": DEFAULT_MODELS,
        "models_dir": os.path.abspath(args.models_dir),
        "quant": args.quant,
        "sentinel_repeat": not args.no_sentinel,
    }
    write_run_metadata(out_csv, args.device_name, scenario_cfg)

    stop_event = thread = None
    if not args.no_system_metrics:
        stop_event, thread = start_background_monitor(out_sys, args.sys_interval_sec)

    try:
        with open(out_csv, "w", newline="") as fcsv, open(out_steps, "w", newline="") as fsteps:
            writer = csv.writer(fcsv)
            writer.writerow(RESULT_COLUMNS)
            steps_writer = csv.writer(fsteps)
            steps_writer.writerow(["config_id", "step_idx", "step_time_ms"])

            plan = [(m, False) for m in DEFAULT_MODELS]
            if not args.no_sentinel:
                plan.append((DEFAULT_MODELS[0], True))
            for model_cfg, is_sentinel in plan:
                print(f"=== {model_cfg['name']}{' (sentinel)' if is_sentinel else ''} ===", flush=True)
                model_path = os.path.join(args.models_dir,
                                          model_cfg["gguf_filename"].replace("q4_k_m", args.quant))
                llama_kwargs = dict(
                    model_path=model_path, n_ctx=args.n_ctx, n_threads=args.n_threads,
                    n_gpu_layers=args.n_gpu_layers, logits_all=False, verbose=False,
                )
                if args.n_ubatch is not None:
                    llama_kwargs["n_ubatch"] = args.n_ubatch
                llm = Llama(**llama_kwargs)
                n_vocab = llm.n_vocab()
                prompt_text = prompts[model_cfg["prompt_key"]]["prompt"]
                tokens = llm.tokenize(prompt_text.encode("utf-8"), add_bos=False)
                print(f"n_tokens={len(tokens)} n_vocab={n_vocab}", flush=True)

                for _ in range(args.warmup_runs):
                    run_single_batch(llm, tokens, n_vocab, args.max_new_tokens)

                for i in range(args.runs_per_config):
                    config_id = f"{model_cfg['name']}{'_sentinel' if is_sentinel else ''}_run={i}"
                    m = run_single_batch(llm, tokens, n_vocab, args.max_new_tokens)
                    for step_idx, t in enumerate(m["step_times_ms"]):
                        steps_writer.writerow([config_id, step_idx, t])
                    row = _row_from_metrics(
                        model_cfg, config_id, args.prompt_length, args.max_new_tokens,
                        args.n_ctx, args.n_threads, args.n_gpu_layers, args.n_ubatch,
                        prompt_text, m, gpu_backend_label=args.gpu_backend_label,
                        quantization=args.quant.upper(), is_sentinel=is_sentinel,
                    )
                    writer.writerow(row)
                    fcsv.flush()
                    print(
                        f"  run {i}: prefill_tps={m['prefill_toks_per_sec']:.2f} "
                        f"decode_tps={m['decode_toks_per_sec']:.2f} ttft_ms={m['ttft_ms']:.1f} "
                        f"tpot_ms={m['tpot_ms']:.2f}",
                        flush=True,
                    )

                llm.close()
                del llm
    finally:
        if stop_event is not None:
            stop_event.set()
        if thread is not None:
            thread.join(timeout=2.0)

    print(f"\nDONE. Results written to: {run_dir}")


if __name__ == "__main__":
    main()
