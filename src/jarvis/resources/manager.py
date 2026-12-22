"""Central JARVIS Resource Manager coordinating discovery, profiles, lifecycle, scheduling, and benchmarks."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

from .benchmarks import (
    BenchmarkStore,
    run_ollama_embed_benchmark,
    run_ollama_llm_benchmark,
    run_whisper_benchmark,
)
from .lifecycle import ModelLifecycleManager
from .models import (
    AdmissionDecision,
    BenchmarkRecord,
    HardwareSnapshot,
    LocalModelInfo,
    ProfileBudget,
    ResourceProfile,
    SoftwareInventory,
)
from .profiles import ProfileEngine
from .scanner import HardwareMonitor, RuntimeScanner
from .scheduler import WorkloadKind, WorkloadScheduler


class ResourceManager:
    """Facade owning runtime hardware/software telemetry, profile state, VRAM admission, and benchmarks."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self._lock = threading.Lock()
        self.monitor = HardwareMonitor()
        self.profiles = ProfileEngine()
        self.lifecycle = ModelLifecycleManager()
        self.scheduler = WorkloadScheduler(self.profiles)
        self.benchmarks = BenchmarkStore(db_path)
        self._last_snapshot: HardwareSnapshot | None = None
        self._last_inventory: SoftwareInventory | None = None
        self._last_inv_ts: float = 0.0
        self._voice_stage: str = "idle"
        self._intensive_requested: bool = False

    def close(self) -> None:
        self.benchmarks.close()

    def set_voice_stage(self, stage: str) -> None:
        self._voice_stage = stage
        self.refresh_profile()

    def set_manual_profile(self, profile: ResourceProfile | None) -> ProfileBudget:
        self.profiles.set_manual_profile(profile)
        return self.refresh_profile()

    def sample_hardware(self) -> HardwareSnapshot:
        snap = self.monitor.sample()
        with self._lock:
            self._last_snapshot = snap
        self.scheduler.update(
            snap,
            voice_active=self._voice_stage in ("wake", "listening", "processing", "speaking"),
            intensive_requested=self._intensive_requested,
        )
        return snap

    def refresh_profile(self) -> ProfileBudget:
        snap = self._last_snapshot or self.monitor.sample()
        with self._lock:
            self._last_snapshot = snap
        return self.scheduler.update(
            snap,
            voice_active=self._voice_stage in ("wake", "listening", "processing", "speaking"),
            intensive_requested=self._intensive_requested,
        )

    def scan_software(self, *, force: bool = False, max_age_s: float = 30.0) -> SoftwareInventory:
        now = time.monotonic()
        with self._lock:
            if not force and self._last_inventory is not None and (now - self._last_inv_ts) < max_age_s:
                return self._last_inventory
            snap = self._last_snapshot
        if snap is None:
            snap = self.sample_hardware()
        vram_mb = snap.primary_gpu.total_vram_mb if snap.primary_gpu else 0.0
        inv = RuntimeScanner(vram_total_mb=vram_mb).scan()
        with self._lock:
            self._last_inventory = inv
            self._last_inv_ts = time.monotonic()
        return inv

    def admit_local_model(
        self,
        model_name: str,
        *,
        requested_num_ctx: int | None = None,
    ) -> AdmissionDecision:
        """Check whether loading `model_name` on local hardware is safe right now."""
        snap = self._last_snapshot or self.sample_hardware()
        inv = self.scan_software()
        info = next((m for m in inv.local_models if m.name == model_name), None)
        if info is None:
            info = LocalModelInfo(name=model_name, provider="ollama", size_gb=4.0, estimated_vram_mb=3600.0, fits_vram=True)
        residents = tuple(m for m in inv.local_models if m.loaded)
        return self.lifecycle.evaluate_llm_load(
            info,
            snap,
            resident_models=residents,
            requested_num_ctx=requested_num_ctx,
        )

    def can_run(self, kind: WorkloadKind) -> bool:
        self.refresh_profile()
        return self.scheduler.can_run_background(kind)

    def unload_model(self, model_name: str) -> bool:
        ok = bool(self.lifecycle.evict_all_ollama(exclude="") if model_name == "*" else self.lifecycle._evict_fn(model_name))
        if ok:
            with self._lock:
                self._last_inv_ts = 0.0
        return ok

    def run_benchmarks(self, targets: tuple[str, ...] = ("qwen3.5:4b", "bge-m3:latest", "whisper")) -> list[BenchmarkRecord]:
        """Run reproducible hardware/model benchmarks and store results for routing optimization."""
        results: list[BenchmarkRecord] = []
        if "qwen3.5:4b" in targets:
            rec = run_ollama_llm_benchmark("qwen3.5:4b", num_ctx=4096)
            self.benchmarks.record(rec)
            results.append(rec)
        if "bge-m3:latest" in targets:
            rec = run_ollama_embed_benchmark("bge-m3:latest")
            self.benchmarks.record(rec)
            results.append(rec)
        if "whisper" in targets:
            cpu_rec = run_whisper_benchmark("small.en", device="cpu")
            self.benchmarks.record(cpu_rec)
            results.append(cpu_rec)
            cuda_rec = run_whisper_benchmark("small.en", device="cuda")
            self.benchmarks.record(cuda_rec)
            results.append(cuda_rec)
        with self._lock:
            self._last_inv_ts = 0.0
        return results

    async def run_benchmarks_async(self, targets: tuple[str, ...] = ("qwen3.5:4b", "bge-m3:latest", "whisper")) -> list[BenchmarkRecord]:
        return await asyncio.to_thread(self.run_benchmarks, targets)

    def hud_snapshot(
        self,
        *,
        active_agents: list[dict[str, Any]] | None = None,
        bg_tasks: list[dict[str, Any]] | None = None,
        active_model: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Real telemetry + runtime snapshot payload consumed by the HUD Resources dashboard."""
        snap = self.sample_hardware()
        inv = self.scan_software()
        budget = self.scheduler.budget or self.refresh_profile()
        latest_bench = [rec.to_dict() for rec in self.benchmarks.latest().values()]
        return {
            "hardware": snap.to_dict(),
            "software": inv.to_dict(),
            "profile": budget.to_dict(),
            "manual_profile": self.profiles.manual_profile,
            "gpu_owner": self.lifecycle.active_gpu_owner,
            "workload_slots": self.scheduler.active_counts(),
            "active_agents": active_agents or [],
            "bg_tasks": bg_tasks or [],
            "active_model": active_model,
            "benchmarks": latest_bench,
            "decisions": self.benchmarks.recent_decisions(12),
        }
