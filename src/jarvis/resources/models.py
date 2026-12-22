"""Immutable domain models for the JARVIS Resource Manager."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ResourceProfile = Literal["idle", "interactive", "intensive", "low_resource", "battery"]


@dataclass(frozen=True)
class CpuInfo:
    """Live CPU specification and utilization metrics."""

    model: str
    architecture: str
    physical_cores: int
    logical_threads: int
    utilization_percent: float
    max_clock_mhz: float = 0.0
    current_clock_mhz: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemoryInfo:
    """System RAM and pagefile/swap pressure snapshot."""

    total_gb: float
    available_gb: float
    used_gb: float
    percent: float
    swap_total_gb: float = 0.0
    swap_used_gb: float = 0.0
    swap_percent: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GpuInfo:
    """Physical GPU compute and memory telemetry."""

    index: int
    name: str
    vendor: str
    total_vram_mb: float
    used_vram_mb: float
    free_vram_mb: float
    utilization_percent: float
    temp_c: float | None = None
    power_w: float | None = None
    driver_version: str = ""
    compute_cap: str = ""
    pstate: str = ""
    is_discrete: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DiskInfo:
    """Storage volume capacity and optional measured throughput."""

    mount: str
    free_gb: float
    total_gb: float
    percent: float
    bus_type: str = ""
    media_type: str = ""
    read_mb_s: float | None = None
    write_mb_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatteryInfo:
    """Laptop power source and charge state."""

    present: bool
    plugged: bool
    percent: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HardwareSnapshot:
    """Point-in-time verified hardware state (no synthetic/simulated metrics)."""

    timestamp: str
    os_name: str
    os_version: str
    cpu: CpuInfo
    memory: MemoryInfo
    gpus: tuple[GpuInfo, ...] = ()
    disks: tuple[DiskInfo, ...] = ()
    battery: BatteryInfo | None = None
    net_down_kbps: float = 0.0
    net_up_kbps: float = 0.0
    acceleration_apis: tuple[str, ...] = ()
    top_processes: tuple[dict[str, Any], ...] = ()

    @property
    def primary_gpu(self) -> GpuInfo | None:
        for gpu in self.gpus:
            if gpu.is_discrete:
                return gpu
        return self.gpus[0] if self.gpus else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "os_name": self.os_name,
            "os_version": self.os_version,
            "cpu": self.cpu.to_dict(),
            "memory": self.memory.to_dict(),
            "gpus": [g.to_dict() for g in self.gpus],
            "primary_gpu": self.primary_gpu.to_dict() if self.primary_gpu else None,
            "disks": [d.to_dict() for d in self.disks],
            "battery": self.battery.to_dict() if self.battery else None,
            "net_down_kbps": self.net_down_kbps,
            "net_up_kbps": self.net_up_kbps,
            "acceleration_apis": list(self.acceleration_apis),
            "top_processes": [dict(p) for p in self.top_processes],
        }


@dataclass(frozen=True)
class LocalModelInfo:
    """Catalogued local LLM, vision, audio, or embedding model."""

    name: str
    provider: str  # ollama | lmstudio | huggingface | whisper
    size_gb: float
    params: str = ""
    quant: str = ""
    context_length: int = 0
    capabilities: tuple[str, ...] = ()
    estimated_vram_mb: float = 0.0
    estimated_ram_spill_mb: float = 0.0
    fits_vram: bool = False
    loaded: bool = False
    active_vram_mb: float = 0.0
    is_cloud_proxy: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "capabilities": list(self.capabilities),
        }


@dataclass(frozen=True)
class SoftwareInventory:
    """Discovered local runtimes, toolchains, accelerators, and models."""

    scanned_at: str
    ollama_running: bool = False
    ollama_version: str = ""
    ollama_cuda_dirs: tuple[str, ...] = ()
    lmstudio_running: bool = False
    omnivoice_python: str = ""
    omnivoice_cuda: bool = False
    winrt_ocr_langs: tuple[str, ...] = ()
    ffmpeg_path: str = ""
    hf_cache_dir: str = ""
    whisper_cache_dir: str = ""
    dev_tools: dict[str, str] = field(default_factory=dict)
    local_models: tuple[LocalModelInfo, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "scanned_at": self.scanned_at,
            "ollama_running": self.ollama_running,
            "ollama_version": self.ollama_version,
            "ollama_cuda_dirs": list(self.ollama_cuda_dirs),
            "lmstudio_running": self.lmstudio_running,
            "omnivoice_python": self.omnivoice_python,
            "omnivoice_cuda": self.omnivoice_cuda,
            "winrt_ocr_langs": list(self.winrt_ocr_langs),
            "ffmpeg_path": self.ffmpeg_path,
            "hf_cache_dir": self.hf_cache_dir,
            "whisper_cache_dir": self.whisper_cache_dir,
            "dev_tools": dict(self.dev_tools),
            "local_models": [m.to_dict() for m in self.local_models],
        }


@dataclass(frozen=True)
class ProfileBudget:
    """Resource limits enforced under a given execution profile."""

    profile: ResourceProfile
    reason: str
    max_agents: int
    max_bg_tasks: int
    allow_embeddings: bool
    allow_omnivoice: bool
    prefer_cuda_stt: bool
    stt_model: str
    default_num_ctx: int
    ollama_keep_alive: str | int
    telemetry_interval_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AdmissionDecision:
    """Result of checking VRAM/RAM safety before loading a local workload/model."""

    allowed: bool
    reason: str
    model: str
    num_ctx: int
    device: str = "cuda"
    evict_models: tuple[str, ...] = ()
    fallback_model: str | None = None
    fallback_provider: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "evict_models": list(self.evict_models),
        }


@dataclass(frozen=True)
class BenchmarkRecord:
    """Single measured runtime benchmark stored for intelligent routing."""

    target: str
    backend: str
    ok: bool
    cold_ms: float | None = None
    warm_ms: float | None = None
    load_ms: float | None = None
    tok_per_s: float | None = None
    vram_mb: float | None = None
    tool_ok: bool | None = None
    error: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
