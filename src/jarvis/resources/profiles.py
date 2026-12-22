"""Adaptive hardware-aware execution profiles with hysteresis and OS headroom protection."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from .models import HardwareSnapshot, ProfileBudget, ResourceProfile


@dataclass(frozen=True)
class ProfileThresholds:
    """Dynamic safety limits preserving Windows / foreground responsiveness."""

    ram_low_gb: float = 1.5
    ram_recover_gb: float = 2.4
    ram_reserve_gb: float = 1.5
    cpu_reserve_percent: float = 15.0
    gpu_temp_throttle_c: float = 86.0
    disk_low_gb: float = 5.0
    hysteresis_s: float = 12.0


_BUDGETS: dict[ResourceProfile, ProfileBudget] = {
    "idle": ProfileBudget(
        profile="idle",
        reason="Idle monitoring and opportunistic local indexing",
        max_agents=1,
        max_bg_tasks=1,
        allow_embeddings=True,
        allow_omnivoice=True,
        prefer_cuda_stt=True,
        stt_model="small.en",
        default_num_ctx=4096,
        ollama_keep_alive="3m",
        telemetry_interval_s=2.0,
    ),
    "interactive": ProfileBudget(
        profile="interactive",
        reason="Real-time voice pipeline active — prioritizing low latency",
        max_agents=1,
        max_bg_tasks=0,
        allow_embeddings=False,
        allow_omnivoice=True,
        prefer_cuda_stt=True,
        stt_model="small.en",
        default_num_ctx=4096,
        ollama_keep_alive="10m",
        telemetry_interval_s=1.0,
    ),
    "intensive": ProfileBudget(
        profile="intensive",
        reason="AC power and sufficient RAM/GPU headroom for multi-agent work",
        max_agents=3,
        max_bg_tasks=2,
        allow_embeddings=True,
        allow_omnivoice=True,
        prefer_cuda_stt=True,
        stt_model="small.en",
        default_num_ctx=8192,
        ollama_keep_alive="5m",
        telemetry_interval_s=1.0,
    ),
    "low_resource": ProfileBudget(
        profile="low_resource",
        reason="Tight RAM, disk, or thermal headroom — shedding load to keep OS responsive",
        max_agents=1,
        max_bg_tasks=0,
        allow_embeddings=False,
        allow_omnivoice=False,
        prefer_cuda_stt=False,
        stt_model="base.en",
        default_num_ctx=2048,
        ollama_keep_alive=0,
        telemetry_interval_s=3.0,
    ),
    "battery": ProfileBudget(
        profile="battery",
        reason="Running on battery — conserving GPU and CPU power",
        max_agents=1,
        max_bg_tasks=0,
        allow_embeddings=False,
        allow_omnivoice=False,
        prefer_cuda_stt=False,
        stt_model="base.en",
        default_num_ctx=2048,
        ollama_keep_alive=0,
        telemetry_interval_s=3.0,
    ),
}


class ProfileEngine:
    """Computes active execution profile from live hardware telemetry and interaction state."""

    def __init__(
        self,
        thresholds: ProfileThresholds | None = None,
        *,
        now_fn: Callable[[], float] = time.monotonic,
        hysteresis_s: float | None = None,
        manual_profile: ResourceProfile | None = None,
    ) -> None:
        base = thresholds or ProfileThresholds()
        if hysteresis_s is not None:
            base = ProfileThresholds(
                ram_low_gb=base.ram_low_gb,
                ram_recover_gb=base.ram_recover_gb,
                ram_reserve_gb=base.ram_reserve_gb,
                cpu_reserve_percent=base.cpu_reserve_percent,
                gpu_temp_throttle_c=base.gpu_temp_throttle_c,
                disk_low_gb=base.disk_low_gb,
                hysteresis_s=hysteresis_s,
            )
        self.thresholds = base
        self._now = now_fn
        self.manual_profile: ResourceProfile | None = manual_profile
        self._current: ResourceProfile = "idle"
        self._low_since: float = 0.0

    @property
    def current_profile(self) -> ResourceProfile:
        return self._current

    def set_manual_profile(self, profile: ResourceProfile | None) -> None:
        self.manual_profile = profile

    def _is_severe_pressure(self, snap: HardwareSnapshot) -> str | None:
        if snap.memory.available_gb < self.thresholds.ram_low_gb:
            return f"low RAM ({snap.memory.available_gb:.2f} GiB free < {self.thresholds.ram_low_gb:.1f} GiB)"
        gpu = snap.primary_gpu
        if gpu and gpu.temp_c is not None and gpu.temp_c >= self.thresholds.gpu_temp_throttle_c:
            return f"high GPU temp ({gpu.temp_c:.0f}C)"
        if snap.disks and min(d.free_gb for d in snap.disks) < self.thresholds.disk_low_gb:
            low_d = min(snap.disks, key=lambda d: d.free_gb)
            return f"low disk on {low_d.mount} ({low_d.free_gb:.1f} GB free)"
        return None

    def evaluate(
        self,
        snap: HardwareSnapshot,
        *,
        voice_active: bool = False,
        intensive_requested: bool = False,
    ) -> ProfileBudget:
        """Select the safest active profile while honoring foreground reserves and hysteresis."""
        now = self._now()
        pressure_reason = self._is_severe_pressure(snap)
        if pressure_reason:
            self._current = "low_resource"
            self._low_since = now
            base = _BUDGETS["low_resource"]
            return ProfileBudget(**{**base.to_dict(), "reason": f"Low-Resource: {pressure_reason}"})

        if self._current == "low_resource":
            ram_ok = snap.memory.available_gb >= self.thresholds.ram_recover_gb
            if not ram_ok or (now - self._low_since) < self.thresholds.hysteresis_s:
                return _BUDGETS["low_resource"]

        if self.manual_profile is not None:
            self._current = self.manual_profile
            base = _BUDGETS[self.manual_profile]
            return ProfileBudget(**{**base.to_dict(), "reason": f"Manual override: {base.profile}"})

        if voice_active:
            self._current = "interactive"
        elif snap.battery and snap.battery.present and not snap.battery.plugged:
            self._current = "battery"
        elif intensive_requested and snap.memory.available_gb >= 3.0 and snap.cpu.utilization_percent < 75.0:
            self._current = "intensive"
        else:
            self._current = "idle"
        return _BUDGETS[self._current]
