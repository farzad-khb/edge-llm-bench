"""Shared, reference-counted access to NVML."""

import threading
from typing import NamedTuple, Optional

# NVML utilization is averaged over 1/6 to 1 s, so faster polling adds little.
DEFAULT_INTERVAL_SEC = 0.2

_lock = threading.Lock()
_refcount = 0
_pynvml = None
_unavailable_reason: Optional[str] = None


class GpuSnapshot(NamedTuple):
    gpu_util: Optional[float]
    gpu_mem_used_mib: Optional[float]
    gpu_power_w: Optional[float]
    gpu_temp_c: Optional[float]


def acquire() -> bool:
    global _refcount, _pynvml, _unavailable_reason
    with _lock:
        if _refcount > 0:
            _refcount += 1
            return _pynvml is not None
        if _unavailable_reason is not None:
            return False
        try:
            import pynvml
            pynvml.nvmlInit()
        except Exception as exc:
            _unavailable_reason = repr(exc)
            return False
        _pynvml = pynvml
        _refcount = 1
        return True


def release() -> None:
    global _refcount
    with _lock:
        if _refcount <= 0:
            return
        _refcount -= 1
        if _refcount == 0 and _pynvml is not None:
            try:
                _pynvml.nvmlShutdown()
            except Exception:
                pass


def unavailable_reason() -> Optional[str]:
    return _unavailable_reason


def get_handle(gpu_index: int = 0):
    if _pynvml is None:
        raise RuntimeError("gpu_sampler.get_handle() called without a successful acquire()")
    return _pynvml.nvmlDeviceGetHandleByIndex(gpu_index)


def get_device_name(handle) -> Optional[str]:
    if _pynvml is None:
        return None
    try:
        name = _pynvml.nvmlDeviceGetName(handle)
        return name.decode() if isinstance(name, bytes) else name
    except Exception:
        return None


def query(handle, include_temp: bool = True) -> Optional[GpuSnapshot]:
    """Take one reading. Returns None on any NVML error."""
    if _pynvml is None:
        return None
    try:
        util = _pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem = _pynvml.nvmlDeviceGetMemoryInfo(handle)
        power_mw = _pynvml.nvmlDeviceGetPowerUsage(handle)
        temp_c = None
        if include_temp:
            temp_c = float(_pynvml.nvmlDeviceGetTemperature(handle, _pynvml.NVML_TEMPERATURE_GPU))
        return GpuSnapshot(
            gpu_util=float(util.gpu),
            gpu_mem_used_mib=mem.used / (1024 ** 2),
            gpu_power_w=power_mw / 1000.0,
            gpu_temp_c=temp_c,
        )
    except Exception:
        return None
