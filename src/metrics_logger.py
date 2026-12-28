import csv
import platform
import subprocess
import time
import threading
from typing import Any, Dict, Tuple, Optional

import psutil

from src import gpu_sampler

_IS_MACOS = platform.system() == "Darwin"


def _query_powermetrics() -> Optional[tuple]:
    """GPU utilization and power on macOS. Needs passwordless sudo for powermetrics."""
    try:
        import plistlib
        out = subprocess.run(
            ["sudo", "-n", "powermetrics", "-n", "1", "-i", "200",
             "--samplers", "cpu_power,gpu_power", "--format", "plist"],
            capture_output=True, timeout=5,
        ).stdout
        data = plistlib.loads(out.rstrip(b"\x00"))
        proc = data.get("processor", {})
        gpu_power_mw = proc.get("gpu_power")
        if gpu_power_mw is None:
            return None
        gpu_power_w = gpu_power_mw / 1000.0  # powermetrics reports mW
        gpu = data.get("gpu", {})
        gpu_util = 100.0 * (1.0 - gpu["idle_ratio"]) if gpu.get("idle_ratio") is not None else None
        return gpu_util, None, gpu_power_w, None
    except Exception:
        return None


def _query_nvidia_smi() -> Optional[tuple]:
    """Return (gpu_util, mem_used_MiB, power_W, temp_C), or None if unavailable."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, encoding="utf-8").strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None

    line = out.splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != 4:
        return None

    gpu_util = float(parts[0])
    mem_used = float(parts[1])
    power_w = float(parts[2])
    temp_c = float(parts[3])
    return gpu_util, mem_used, power_w, temp_c


def start_background_monitor(
    log_path: str,
    interval_sec: Optional[float] = None,
    gpu_index: int = 0,
) -> Tuple[threading.Event, threading.Thread, Dict[str, Any]]:
    """Log GPU, CPU and RAM usage to a CSV from a background thread.

    The GPU backend is NVML, then nvidia-smi, then powermetrics (macOS).
    """
    requested_interval_sec = interval_sec if interval_sec is not None else gpu_sampler.DEFAULT_INTERVAL_SEC

    backend = "unavailable"
    unavailable_reason = None
    handle = None
    if gpu_sampler.acquire():
        backend = "nvml"
        handle = gpu_sampler.get_handle(gpu_index)
        actual_interval_sec = requested_interval_sec
    elif _query_nvidia_smi() is not None:
        backend = "nvidia_smi_fallback"
        actual_interval_sec = max(requested_interval_sec, 1.0)
        print(
            f"[metrics_logger] pynvml unavailable ({gpu_sampler.unavailable_reason()}); "
            f"falling back to nvidia-smi subprocess sampling at {actual_interval_sec}s interval."
        )
    elif _IS_MACOS and _query_powermetrics() is not None:
        backend = "powermetrics"
        actual_interval_sec = max(requested_interval_sec, 1.0)
        print(
            f"[metrics_logger] No NVIDIA GPU backend available (expected on macOS); "
            f"using powermetrics at {actual_interval_sec}s interval."
        )
    else:
        unavailable_reason = gpu_sampler.unavailable_reason()
        actual_interval_sec = requested_interval_sec
        print(f"[metrics_logger] No GPU metrics backend available ({unavailable_reason}); logging CPU/RAM only.")

    backend_info: Dict[str, Any] = {
        "backend": backend,
        "requested_interval_sec": requested_interval_sec,
        "actual_interval_sec": actual_interval_sec,
        "unavailable_reason": unavailable_reason,
    }

    stop_event = threading.Event()

    def _loop():
        try:
            with open(log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "gpu_util",
                    "gpu_mem_MiB",
                    "gpu_power_W",
                    "gpu_temp_C",
                    "cpu_util_percent",
                    "ram_used_MiB",
                    "ram_percent",
                ])

                psutil.cpu_percent(interval=None)

                while not stop_event.is_set():
                    ts = time.time()

                    gpu_util = mem_used = power_w = temp_c = None
                    try:
                        if backend == "nvml":
                            snap = gpu_sampler.query(handle, include_temp=True)
                            if snap is not None:
                                gpu_util = snap.gpu_util
                                mem_used = snap.gpu_mem_used_mib
                                power_w = snap.gpu_power_w
                                temp_c = snap.gpu_temp_c
                        elif backend == "nvidia_smi_fallback":
                            res = _query_nvidia_smi()
                            if res is not None:
                                gpu_util, mem_used, power_w, temp_c = res
                        elif backend == "powermetrics":
                            res = _query_powermetrics()
                            if res is not None:
                                gpu_util, mem_used, power_w, temp_c = res
                    except Exception as exc:
                        print(f"[metrics_logger] GPU sample failed, logging blank: {exc!r}")

                    vm = psutil.virtual_memory()
                    cpu_util = psutil.cpu_percent(interval=None)

                    writer.writerow([
                        ts,
                        gpu_util,
                        mem_used,
                        power_w,
                        temp_c,
                        cpu_util,
                        vm.used / (1024 ** 2),
                        vm.percent,
                    ])
                    f.flush()
                    time.sleep(actual_interval_sec)
        finally:
            if backend == "nvml":
                gpu_sampler.release()

    thread = threading.Thread(target=_loop, daemon=True)
    thread.start()
    return stop_event, thread, backend_info
