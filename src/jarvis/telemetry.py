"""Live machine telemetry sampler delegating to HardwareMonitor (recoverable NVML + RAM/swap/GPU)."""

from __future__ import annotations

import threading
from typing import Any

from .resources.scanner import HardwareMonitor

_monitor_lock = threading.Lock()
_monitor: HardwareMonitor | None = None


def _get_monitor() -> HardwareMonitor:
    global _monitor
    with _monitor_lock:
        if _monitor is None:
            _monitor = HardwareMonitor()
        return _monitor


def sample() -> dict[str, Any]:
    """Return HUD-compatible live telemetry metrics backed by HardwareMonitor."""
    snap = _get_monitor().sample()
    gpu = snap.primary_gpu
    return {
        "cpu_percent": snap.cpu.utilization_percent,
        "cpu_model": snap.cpu.model,
        "cpu_cores": snap.cpu.physical_cores,
        "cpu_threads": snap.cpu.logical_threads,
        "ram_percent": snap.memory.percent,
        "ram_used_gb": snap.memory.used_gb,
        "ram_total_gb": snap.memory.total_gb,
        "ram_available_gb": snap.memory.available_gb,
        "swap_used_gb": snap.memory.swap_used_gb,
        "swap_percent": snap.memory.swap_percent,
        "gpu": (
            {
                "name": gpu.name,
                "percent": gpu.utilization_percent,
                "vram_used_gb": round(gpu.used_vram_mb / 1024.0, 2),
                "vram_free_gb": round(gpu.free_vram_mb / 1024.0, 2),
                "vram_total_gb": round(gpu.total_vram_mb / 1024.0, 2),
                "temp_c": gpu.temp_c,
                "power_w": gpu.power_w,
                "driver": gpu.driver_version,
                "compute_cap": gpu.compute_cap,
            }
            if gpu
            else None
        ),
        "disks": [
            {"mount": d.mount, "free_gb": d.free_gb, "total_gb": d.total_gb, "percent": d.percent}
            for d in snap.disks
        ],
        "net_down_kbps": snap.net_down_kbps,
        "net_up_kbps": snap.net_up_kbps,
        "battery": (
            {"percent": snap.battery.percent, "plugged": snap.battery.plugged}
            if snap.battery
            else None
        ),
        "top": [dict(p) for p in snap.top_processes],
        "acceleration_apis": list(snap.acceleration_apis),
    }
