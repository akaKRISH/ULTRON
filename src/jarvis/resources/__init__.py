"""JARVIS local resource discovery, adaptive lifecycle, scheduling, and benchmark subsystem."""

from . import omnivoice_bridge
from .benchmarks import (
    BenchmarkStore,
    run_ollama_embed_benchmark,
    run_ollama_llm_benchmark,
    run_whisper_benchmark,
)
from .lifecycle import ModelLifecycleManager, configure_cuda_env, evict_ollama_model
from .manager import ResourceManager
from .models import (
    AdmissionDecision,
    BatteryInfo,
    BenchmarkRecord,
    CpuInfo,
    DiskInfo,
    GpuInfo,
    HardwareSnapshot,
    LocalModelInfo,
    MemoryInfo,
    ProfileBudget,
    ResourceProfile,
    SoftwareInventory,
)
from .profiles import ProfileEngine, ProfileThresholds
from .scanner import HardwareMonitor, RuntimeScanner, discover_ollama_cuda_dirs
from .scheduler import WorkloadKind, WorkloadScheduler

__all__ = [
    "AdmissionDecision",
    "BatteryInfo",
    "BenchmarkRecord",
    "BenchmarkStore",
    "CpuInfo",
    "DiskInfo",
    "GpuInfo",
    "HardwareMonitor",
    "HardwareSnapshot",
    "LocalModelInfo",
    "MemoryInfo",
    "ModelLifecycleManager",
    "ProfileBudget",
    "ProfileEngine",
    "ProfileThresholds",
    "ResourceManager",
    "ResourceProfile",
    "RuntimeScanner",
    "SoftwareInventory",
    "WorkloadKind",
    "WorkloadScheduler",
    "configure_cuda_env",
    "discover_ollama_cuda_dirs",
    "evict_ollama_model",
    "omnivoice_bridge",
    "run_ollama_embed_benchmark",
    "run_ollama_llm_benchmark",
    "run_whisper_benchmark",
]
