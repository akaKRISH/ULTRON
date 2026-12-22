"""Tests for ResourceManager adaptive profiles, model admission/eviction, scheduling, and benchmarks."""

from __future__ import annotations

import pytest


def _snap(
    *,
    avail_gb: float = 4.2,
    total_gb: float = 15.64,
    cpu_pct: float = 22.0,
    vram_free_mb: float = 5800.0,
    vram_total_mb: float = 6144.0,
    gpu_temp_c: float | None = 45.0,
    plugged: bool = True,
    c_free_gb: float = 28.0,
):
    from jarvis.resources.models import BatteryInfo, CpuInfo, DiskInfo, GpuInfo, HardwareSnapshot, MemoryInfo

    return HardwareSnapshot(
        timestamp="2026-11-29T01:00:00Z",
        os_name="Windows",
        os_version="10.0.26300",
        cpu=CpuInfo("i5-13420H", "x86_64", 8, 12, cpu_pct, 2100.0, 2100.0),
        memory=MemoryInfo(total_gb, avail_gb, round(total_gb - avail_gb, 2), round(100 * (1 - avail_gb / total_gb), 1)),
        gpus=(
            GpuInfo(
                index=0,
                name="NVIDIA GeForce RTX 3050 6GB Laptop GPU",
                vendor="nvidia",
                total_vram_mb=vram_total_mb,
                used_vram_mb=vram_total_mb - vram_free_mb,
                free_vram_mb=vram_free_mb,
                utilization_percent=10.0,
                temp_c=gpu_temp_c,
                power_w=12.0,
                driver_version="610.91",
                compute_cap="8.6",
                pstate="P5",
                is_discrete=True,
            ),
        ),
        disks=(DiskInfo("C:\\", c_free_gb, 426.0, 93.0), DiskInfo("E:\\", 29.0, 50.0, 42.0)),
        battery=BatteryInfo(True, plugged, 95.0),
    )


def test_profile_engine_transitions_interactive_battery_and_low_resource() -> None:
    from jarvis.resources.profiles import ProfileEngine

    clock = {"t": 100.0}
    eng = ProfileEngine(now_fn=lambda: clock["t"], hysteresis_s=10.0)

    # Normal idle on AC with good RAM
    budget = eng.evaluate(_snap(avail_gb=3.5), voice_active=False, intensive_requested=False)
    assert budget.profile == "idle"
    assert budget.allow_embeddings is True

    # Voice becomes active -> immediately switches to interactive and prioritizes voice
    budget = eng.evaluate(_snap(avail_gb=3.5), voice_active=True, intensive_requested=False)
    assert budget.profile == "interactive"
    assert budget.max_agents <= 1
    assert budget.allow_embeddings is False
    assert budget.default_num_ctx == 4096

    # Back to idle then unplug battery -> immediately battery mode
    clock["t"] = 120.0
    budget = eng.evaluate(_snap(avail_gb=3.5, plugged=False), voice_active=False, intensive_requested=False)
    assert budget.profile == "battery"
    assert budget.prefer_cuda_stt is False
    assert budget.ollama_keep_alive == 0

    # Plugged back in + low RAM triggers low_resource immediately when severe
    clock["t"] = 135.0
    budget = eng.evaluate(_snap(avail_gb=1.1, plugged=True), voice_active=False, intensive_requested=False)
    assert budget.profile == "low_resource"
    assert budget.max_bg_tasks == 0
    assert budget.allow_omnivoice is False

    # Brief blip recovery under hysteresis window stays in low_resource until hysteresis elapses
    clock["t"] = 140.0
    budget = eng.evaluate(_snap(avail_gb=3.0, plugged=True), voice_active=False, intensive_requested=False)
    assert budget.profile == "low_resource"

    clock["t"] = 152.0
    budget = eng.evaluate(_snap(avail_gb=3.8, plugged=True), voice_active=False, intensive_requested=True)
    assert budget.profile == "intensive"
    assert budget.max_agents >= 2


def test_lifecycle_manager_rejects_oversized_models_and_evicts_conflicting_vram() -> None:
    from jarvis.resources.lifecycle import ModelLifecycleManager
    from jarvis.resources.models import LocalModelInfo

    evicted: list[str] = []
    mgr = ModelLifecycleManager(evict_fn=lambda name: evicted.append(name) or True)

    qwen4 = LocalModelInfo("qwen3.5:4b", "ollama", 3.32, "4.2B", "Q4_K_M", 262144, ("completion", "vision", "tools"), 3050.0, 0.0, True)
    qwen9 = LocalModelInfo("qwen3.5:9b", "ollama", 6.55, "9.0B", "Q4_K_M", 262144, ("completion", "vision", "tools"), 6700.0, 1200.0, False)

    # 4B fits within 6 GB VRAM when num_ctx is capped to 4096
    d4 = mgr.evaluate_llm_load(qwen4, _snap(vram_free_mb=5800.0, avail_gb=3.2), resident_models=())
    assert d4.allowed is True
    assert d4.num_ctx == 4096

    # 9B must be blocked cleanly rather than crashing/swapping the laptop
    d9 = mgr.evaluate_llm_load(qwen9, _snap(vram_free_mb=5800.0, avail_gb=2.5), resident_models=())
    assert d9.allowed is False
    assert d9.fallback_model == "qwen3.5:4b"
    assert "VRAM" in d9.reason or "RAM" in d9.reason


@pytest.mark.asyncio
async def test_lifecycle_gpu_lease_evicts_ollama_for_omnivoice_and_recovers() -> None:
    from jarvis.resources.lifecycle import ModelLifecycleManager
    from jarvis.resources.models import LocalModelInfo

    evicted: list[str] = []
    mgr = ModelLifecycleManager(
        evict_fn=lambda name: evicted.append(name) or True,
        resident_fn=lambda: (
            LocalModelInfo("qwen3.5:4b", "ollama", 3.32, loaded=True, active_vram_mb=2995.0, fits_vram=True),
        ),
    )

    async with mgr.gpu_lease("omnivoice", required_vram_mb=3200.0, snapshot=_snap(vram_free_mb=2800.0)):
        assert evicted == ["qwen3.5:4b"]
        assert mgr.active_gpu_owner == "omnivoice"

    assert mgr.active_gpu_owner is None


@pytest.mark.asyncio
async def test_workload_scheduler_preempts_background_work_when_voice_is_active() -> None:
    from jarvis.resources.profiles import ProfileEngine
    from jarvis.resources.scheduler import WorkloadScheduler

    eng = ProfileEngine()
    sched = WorkloadScheduler(eng)

    sched.update(_snap(avail_gb=4.0), voice_active=True)
    assert sched.can_run_background("embed") is False
    assert sched.can_run_background("agent") is False

    sched.update(_snap(avail_gb=4.0), voice_active=False, intensive_requested=True)
    assert sched.can_run_background("embed") is True
    assert sched.can_run_background("agent") is True
    assert sched.max_concurrency("agent") >= 2


def test_benchmark_store_persists_and_ranks_verified_models() -> None:
    from jarvis.resources.benchmarks import BenchmarkStore
    from jarvis.resources.models import BenchmarkRecord

    store = BenchmarkStore(":memory:")
    store.record(
        BenchmarkRecord(
            target="qwen3.5:4b",
            backend="ollama",
            ok=True,
            cold_ms=50398.0,
            warm_ms=1984.5,
            load_ms=12345.0,
            tok_per_s=35.7,
            vram_mb=2995.0,
            tool_ok=True,
        )
    )
    store.record(
        BenchmarkRecord(
            target="qwen3.5:9b",
            backend="ollama",
            ok=False,
            error="VRAM exceeded; host RAM spill timeout",
            tool_ok=False,
        )
    )

    latest = store.latest()
    assert latest[("qwen3.5:4b", "ollama")].tool_ok is True
    assert latest[("qwen3.5:4b", "ollama")].tok_per_s == pytest.approx(35.7)
    assert store.best_local_model("ollama") == "qwen3.5:4b"
    store.close()


def test_resource_manager_admits_bounds_and_emits_hud_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    from jarvis import telemetry
    from jarvis.resources.manager import ResourceManager
    from jarvis.resources.models import LocalModelInfo, SoftwareInventory

    mgr = ResourceManager(":memory:")
    fake_snap = _snap(avail_gb=4.0, vram_free_mb=5800.0)
    fake_inv = SoftwareInventory(
        scanned_at="2026-11-29T01:00:00Z",
        ollama_running=True,
        ollama_version="0.40.18",
        local_models=(
            LocalModelInfo("qwen3.5:4b", "ollama", 3.32, fits_vram=True, estimated_vram_mb=3050.0),
            LocalModelInfo("qwen3.5:9b", "ollama", 6.55, fits_vram=False, estimated_vram_mb=6700.0, estimated_ram_spill_mb=1200.0),
        ),
    )
    monkeypatch.setattr(mgr.monitor, "sample", lambda: fake_snap)
    monkeypatch.setattr(mgr, "scan_software", lambda force=False, max_age_s=30.0: fake_inv)

    assert mgr.admit_local_model("qwen3.5:4b").allowed is True
    assert mgr.admit_local_model("qwen3.5:4b").num_ctx == 4096
    assert mgr.admit_local_model("qwen3.5:9b").allowed is False

    mgr.set_voice_stage("listening")
    assert mgr.profiles.current_profile == "interactive"
    assert mgr.can_run("bg_task") is False

    hud = mgr.hud_snapshot(active_agents=[{"id": "a1", "status": "running"}])
    assert hud["profile"]["profile"] == "interactive"
    assert hud["hardware"]["primary_gpu"]["total_vram_mb"] == 6144.0
    assert len(hud["active_agents"]) == 1
    mgr.close()

    # Check backward-compatible telemetry wrapper output
    sample = telemetry.sample()
    for key in ("cpu_percent", "ram_percent", "ram_used_gb", "ram_total_gb", "disks", "top"):
        assert key in sample
