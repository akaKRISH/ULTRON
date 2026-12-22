"""Runtime hardware monitor and local software/AI runtime scanner (Windows + macOS ready)."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from .models import (
    BatteryInfo,
    CpuInfo,
    DiskInfo,
    GpuInfo,
    HardwareSnapshot,
    LocalModelInfo,
    MemoryInfo,
    SoftwareInventory,
)

OLLAMA_DEFAULT_URL = "http://127.0.0.1:11434"
LMSTUDIO_DEFAULT_URL = "http://127.0.0.1:1234"
_REQUIRED_CUDA12_DLLS = ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll")


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _nvml_retry_backoff_s() -> float:
    return 30.0


def _probe_cpu_model() -> str:
    proc = platform.processor().strip()
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if str(name).strip():
                    return str(name).strip()
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            cp = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if cp.returncode == 0 and cp.stdout.strip():
                return cp.stdout.strip()
        except Exception:  # noqa: BLE001
            pass
    return proc or platform.machine() or "Unknown CPU"


def _probe_nvidia_gpus() -> tuple[list[GpuInfo], str | None]:
    """Query all NVIDIA GPUs via pynvml without silently dying on first error."""
    import pynvml

    gpus: list[GpuInfo] = []
    driver = ""
    pynvml.nvmlInit()
    try:
        try:
            raw_drv = pynvml.nvmlSystemGetDriverVersion()
            driver = raw_drv.decode() if isinstance(raw_drv, bytes) else str(raw_drv)
        except Exception:  # noqa: BLE001
            driver = ""
        count = pynvml.nvmlDeviceGetCount()
        for idx in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            raw_name = pynvml.nvmlDeviceGetName(handle)
            name = raw_name.decode() if isinstance(raw_name, bytes) else str(raw_name)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            try:
                temp: float | None = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            except Exception:  # noqa: BLE001
                temp = None
            try:
                power_w: float | None = round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 2)
            except Exception:  # noqa: BLE001
                power_w = None
            try:
                maj, min_ = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
                cap = f"{maj}.{min_}"
            except Exception:  # noqa: BLE001
                cap = ""
            try:
                pstate = f"P{pynvml.nvmlDeviceGetPerformanceState(handle)}"
            except Exception:  # noqa: BLE001
                pstate = ""
            gpus.append(
                GpuInfo(
                    index=idx,
                    name=name,
                    vendor="nvidia",
                    total_vram_mb=round(mem.total / (1024**2), 1),
                    used_vram_mb=round(mem.used / (1024**2), 1),
                    free_vram_mb=round(mem.free / (1024**2), 1),
                    utilization_percent=round(float(util.gpu), 1),
                    temp_c=temp,
                    power_w=power_w,
                    driver_version=driver,
                    compute_cap=cap,
                    pstate=pstate,
                    is_discrete=True,
                )
            )
    finally:
        pynvml.nvmlShutdown()
    return gpus, None


def _detect_acceleration_apis() -> tuple[str, ...]:
    apis: list[str] = []
    if sys.platform == "win32":
        sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
        mapping = (
            ("cuda", sys32 / "nvcuda.dll"),
            ("directml", sys32 / "DirectML.dll"),
            ("vulkan", sys32 / "vulkan-1.dll"),
            ("opencl", sys32 / "OpenCL.dll"),
            ("dxgi", sys32 / "dxgi.dll"),
        )
        for label, dll_path in mapping:
            if dll_path.exists():
                apis.append(label)
    elif sys.platform == "darwin":
        apis.extend(["metal", "coreml", "mps"])
    return tuple(apis)


def _top_processes(limit: int = 6) -> tuple[dict[str, Any], ...]:
    grouped: dict[str, dict[str, Any]] = {}
    for proc in psutil.process_iter(["name", "memory_info", "cpu_percent"]):
        try:
            name = proc.info.get("name") or "unknown"
            mem_info = proc.info.get("memory_info")
            mem_mb = round((mem_info.rss if mem_info else 0) / (1024**2), 1)
            cpu_pct = float(proc.info.get("cpu_percent") or 0.0)
            entry = grouped.setdefault(name, {"name": name, "mem_mb": 0.0, "cpu_percent": 0.0, "count": 0})
            entry["mem_mb"] = round(entry["mem_mb"] + mem_mb, 1)
            entry["cpu_percent"] = round(entry["cpu_percent"] + cpu_pct, 1)
            entry["count"] += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    ranked = sorted(grouped.values(), key=lambda x: x["mem_mb"], reverse=True)
    return tuple(ranked[:limit])


def discover_ollama_cuda_dirs() -> list[str]:
    """Locate existing CUDA 12 runtime DLL directories bundled with Ollama on Windows."""
    if sys.platform != "win32":
        return []
    candidates: list[Path] = []
    env_override = os.environ.get("JARVIS_CUDA_DLL_DIR")
    if env_override:
        candidates.append(Path(env_override))
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        ollama_lib = Path(local_app) / "Programs" / "Ollama" / "lib" / "ollama"
        candidates.extend([ollama_lib / "cuda_v12", ollama_lib])
    found: list[str] = []
    for cand in candidates:
        if not cand.is_dir():
            continue
        if any((cand / dll).exists() for dll in _REQUIRED_CUDA12_DLLS) or cand.name == "ollama":
            s = str(cand)
            if s not in found:
                found.append(s)
    return found


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 2.5) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _detect_winrt_ocr_langs() -> tuple[str, ...]:
    if sys.platform != "win32":
        return ()
    ps = (
        "Add-Type -AssemblyName System.Runtime.WindowsRuntime;"
        "$null=[Windows.Media.Ocr.OcrEngine,Windows.Media.Ocr,ContentType=WindowsRuntime];"
        "([Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | ForEach-Object { $_.LanguageTag }) -join ','"
    )
    try:
        kwargs: dict[str, Any] = {}
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            check=False,
            capture_output=True,
            text=True,
            timeout=6,
            **kwargs,
        )
        if res.returncode == 0:
            return tuple(lang.strip() for lang in res.stdout.strip().split(",") if lang.strip())
    except Exception:  # noqa: BLE001
        pass
    return ()


def _detect_omnivoice_env() -> tuple[str, bool]:
    """Find sibling OmniVoice CUDA Python environment without importing or loading model weights."""
    candidates: list[Path] = []
    if env_py := os.environ.get("JARVIS_OMNIVOICE_PYTHON"):
        candidates.append(Path(env_py))
    home = Path.home()
    candidates.extend([
        home / "PROJECTS" / "OmniVoice" / ".venv" / ("Scripts" if sys.platform == "win32" else "bin") / ("python.exe" if sys.platform == "win32" else "python"),
        Path("E:/PROJECTS/OmniVoice/.venv/Scripts/python.exe"),
    ])
    for exe in candidates:
        if not exe.is_file():
            continue
        try:
            kwargs: dict[str, Any] = {}
            if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            res = subprocess.run(
                [str(exe), "-c", "import importlib.util, torch; print('1' if torch.cuda.is_available() and importlib.util.find_spec('omnivoice') else '0')"],
                check=False,
                capture_output=True,
                text=True,
                timeout=8,
                **kwargs,
            )
            cuda_ok = res.returncode == 0 and res.stdout.strip().endswith("1")
            return str(exe), cuda_ok
        except Exception:  # noqa: BLE001
            return str(exe), False
    return "", False


class HardwareMonitor:
    """Thread-safe hardware telemetry collector with recoverable GPU monitoring."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cpu_model: str | None = None
        self._apis: tuple[str, ...] | None = None
        self._nvml_retry_at: float = 0.0
        self._last_net: tuple[float, int, int] | None = None
        self._last_procs: tuple[float, tuple[dict[str, Any], ...]] = (0.0, ())
        psutil.cpu_percent(interval=None)

    def _sample_gpus(self) -> tuple[GpuInfo, ...]:
        now = time.monotonic()
        if now < self._nvml_retry_at:
            return ()
        try:
            gpus, _ = _probe_nvidia_gpus()
            self._nvml_retry_at = 0.0
            return tuple(gpus)
        except Exception:  # noqa: BLE001
            self._nvml_retry_at = now + _nvml_retry_backoff_s()
            if sys.platform == "darwin" and platform.machine() == "arm64":
                vm = psutil.virtual_memory()
                return (
                    GpuInfo(
                        index=0,
                        name="Apple Silicon Unified GPU",
                        vendor="apple",
                        total_vram_mb=round(vm.total / (1024**2) * 0.65, 1),
                        used_vram_mb=round(vm.used / (1024**2) * 0.35, 1),
                        free_vram_mb=round(vm.available / (1024**2) * 0.65, 1),
                        utilization_percent=0.0,
                        is_discrete=True,
                    ),
                )
            return ()

    def _sample_disks(self) -> tuple[DiskInfo, ...]:
        disks: list[DiskInfo] = []
        seen: set[str] = set()
        for part in psutil.disk_partitions(all=False):
            mount = part.mountpoint
            if mount in seen:
                continue
            if sys.platform == "win32" and ("cdrom" in part.opts.lower() or not part.fstype):
                continue
            if sys.platform == "darwin" and not (mount == "/" or mount.startswith("/Volumes/")):
                continue
            try:
                usage = psutil.disk_usage(mount)
            except OSError:
                continue
            seen.add(mount)
            disks.append(
                DiskInfo(
                    mount=mount,
                    free_gb=round(usage.free / (1024**3), 2),
                    total_gb=round(usage.total / (1024**3), 2),
                    percent=round(float(usage.percent), 1),
                )
            )
        return tuple(disks)

    def _sample_net(self) -> tuple[float, float]:
        now = time.monotonic()
        try:
            nio = psutil.net_io_counters()
            prev = self._last_net
            self._last_net = (now, nio.bytes_recv, nio.bytes_sent)
            if prev and now > prev[0]:
                dt = now - prev[0]
                return (
                    round((nio.bytes_recv - prev[1]) * 8 / dt / 1000, 1),
                    round((nio.bytes_sent - prev[2]) * 8 / dt / 1000, 1),
                )
        except Exception:  # noqa: BLE001
            pass
        return 0.0, 0.0

    def sample(self) -> HardwareSnapshot:
        """Capture one coherent live snapshot across CPU, RAM, GPU, storage, battery, and net."""
        with self._lock:
            if self._cpu_model is None:
                self._cpu_model = _probe_cpu_model()
            if self._apis is None:
                self._apis = _detect_acceleration_apis()

            vm = psutil.virtual_memory()
            swap = psutil.swap_memory()
            freq = psutil.cpu_freq()
            cpu = CpuInfo(
                model=self._cpu_model,
                architecture=platform.machine() or "unknown",
                physical_cores=psutil.cpu_count(logical=False) or 1,
                logical_threads=psutil.cpu_count(logical=True) or 1,
                utilization_percent=round(float(psutil.cpu_percent(interval=None)), 1),
                max_clock_mhz=round(float(freq.max), 1) if freq and freq.max else 0.0,
                current_clock_mhz=round(float(freq.current), 1) if freq and freq.current else 0.0,
            )
            memory = MemoryInfo(
                total_gb=round(vm.total / (1024**3), 2),
                available_gb=round(vm.available / (1024**3), 2),
                used_gb=round(vm.used / (1024**3), 2),
                percent=round(float(vm.percent), 1),
                swap_total_gb=round(swap.total / (1024**3), 2),
                swap_used_gb=round(swap.used / (1024**3), 2),
                swap_percent=round(float(swap.percent), 1),
            )
            gpus = self._sample_gpus()
            disks = self._sample_disks()
            bat_raw = psutil.sensors_battery()
            battery = (
                BatteryInfo(present=True, plugged=bool(bat_raw.power_plugged), percent=float(bat_raw.percent))
                if bat_raw is not None
                else None
            )
            down_kbps, up_kbps = self._sample_net()
            now_mono = time.monotonic()
            if now_mono - self._last_procs[0] >= 3.0:
                self._last_procs = (now_mono, _top_processes())

            return HardwareSnapshot(
                timestamp=_now_iso(),
                os_name=platform.system(),
                os_version=platform.version(),
                cpu=cpu,
                memory=memory,
                gpus=gpus,
                disks=disks,
                battery=battery,
                net_down_kbps=down_kbps,
                net_up_kbps=up_kbps,
                acceleration_apis=self._apis,
                top_processes=self._last_procs[1],
            )


class RuntimeScanner:
    """Discovers local AI servers, models, accelerators, caches, and dev tools without leaking secrets."""

    def __init__(
        self,
        ollama_url: str = OLLAMA_DEFAULT_URL,
        lmstudio_url: str = LMSTUDIO_DEFAULT_URL,
        vram_total_mb: float = 0.0,
    ) -> None:
        self.ollama_url = ollama_url.rstrip("/")
        self.lmstudio_url = lmstudio_url.rstrip("/")
        self.vram_total_mb = vram_total_mb

    def estimate_model_fit(
        self,
        size_bytes: int,
        is_embedding: bool = False,
        context_target: int = 4096,
    ) -> tuple[float, float, bool]:
        """Estimate GPU VRAM needed (MiB), host RAM spillover (MiB), and clean GPU residency fit."""
        if size_bytes <= 0:
            return 0.0, 0.0, False
        base_mb = size_bytes / (1024**2)
        kv_compute_mb = 250.0 if is_embedding else max(380.0, (context_target / 4096.0) * 480.0)
        est_vram_mb = round(base_mb * 0.90 + kv_compute_mb, 1)
        if self.vram_total_mb <= 0:
            return est_vram_mb, round(base_mb * 1.1, 1), False
        # Leave at least 512 MiB headroom for WDDM/CUDA runtime + STT whisper buffer
        usable_mb = max(0.0, self.vram_total_mb - 512.0)
        fits = est_vram_mb <= usable_mb
        spill_mb = 0.0 if fits else round((est_vram_mb - usable_mb) + 512.0, 1)
        return est_vram_mb, spill_mb, fits

    def scan_ollama_models(self) -> tuple[bool, str, list[LocalModelInfo]]:
        """Query local Ollama daemon tags, active /api/ps residents, and /api/show metadata."""
        try:
            ver_data = _http_json(f"{self.ollama_url}/api/version")
            ollama_ver = str(ver_data.get("version") or "")
        except Exception:  # noqa: BLE001
            return False, "", []

        resident: dict[str, dict[str, Any]] = {}
        try:
            ps_data = _http_json(f"{self.ollama_url}/api/ps")
            for item in ps_data.get("models") or []:
                resident[str(item.get("name") or "")] = item
        except Exception:  # noqa: BLE001
            pass

        models: list[LocalModelInfo] = []
        try:
            tags_data = _http_json(f"{self.ollama_url}/api/tags")
            for entry in tags_data.get("models") or []:
                name = str(entry.get("name") or "")
                size_b = int(entry.get("size") or 0)
                is_cloud = name.endswith(":cloud") or size_b == 0
                caps: list[str] = []
                params = ""
                quant = ""
                ctx_len = 0
                if not is_cloud:
                    try:
                        show = _http_json(f"{self.ollama_url}/api/show", {"model": name}, timeout_s=3.0)
                        caps = [str(c) for c in (show.get("capabilities") or [])]
                        details = show.get("details") or {}
                        params = str(details.get("parameter_size") or "")
                        quant = str(details.get("quantization_level") or "")
                        for k, v in (show.get("model_info") or {}).items():
                            if str(k).endswith(".context_length") and isinstance(v, int):
                                ctx_len = v
                                break
                    except Exception:  # noqa: BLE001
                        pass
                est_vram, spill, fits = self.estimate_model_fit(size_b, is_embedding=("embedding" in caps))
                ps_entry = resident.get(name)
                active_vram_mb = round(float(ps_entry.get("size_vram", 0)) / (1024**2), 1) if ps_entry else 0.0
                models.append(
                    LocalModelInfo(
                        name=name,
                        provider="ollama",
                        size_gb=round(size_b / (1024**3), 2),
                        params=params,
                        quant=quant,
                        context_length=ctx_len,
                        capabilities=tuple(caps),
                        estimated_vram_mb=est_vram,
                        estimated_ram_spill_mb=spill,
                        fits_vram=fits,
                        loaded=ps_entry is not None,
                        active_vram_mb=active_vram_mb,
                        is_cloud_proxy=is_cloud,
                    )
                )
        except Exception:  # noqa: BLE001
            pass
        return True, ollama_ver, models

    def scan(self) -> SoftwareInventory:
        """Run complete runtime, cache, and local model discovery."""
        ollama_ok, ollama_ver, ollama_models = self.scan_ollama_models()

        lm_ok = False
        lm_models: list[LocalModelInfo] = []
        try:
            lm_data = _http_json(f"{self.lmstudio_url}/v1/models", timeout_s=1.0)
            lm_ok = True
            for item in lm_data.get("data") or []:
                mid = str(item.get("id") or "")
                if mid and "embed" not in mid.lower():
                    lm_models.append(LocalModelInfo(name=mid, provider="lmstudio", size_gb=0.0, fits_vram=True))
        except Exception:  # noqa: BLE001
            pass

        hf_dir = Path.home() / ".cache" / "huggingface"
        whisper_dir = Path.home() / ".cache" / "whisper"
        omni_py, omni_cuda = _detect_omnivoice_env()
        dev_tools = {
            tool: path
            for tool in ("python", "uv", "node", "npm", "git", "gh", "docker", "code", "ffmpeg")
            if (path := shutil.which(tool))
        }

        return SoftwareInventory(
            scanned_at=_now_iso(),
            ollama_running=ollama_ok,
            ollama_version=ollama_ver,
            ollama_cuda_dirs=tuple(discover_ollama_cuda_dirs()),
            lmstudio_running=lm_ok,
            omnivoice_python=omni_py,
            omnivoice_cuda=omni_cuda,
            winrt_ocr_langs=_detect_winrt_ocr_langs(),
            ffmpeg_path=dev_tools.get("ffmpeg", ""),
            hf_cache_dir=os.path.realpath(hf_dir) if hf_dir.exists() else "",
            whisper_cache_dir=os.path.realpath(whisper_dir) if whisper_dir.exists() else "",
            dev_tools=dev_tools,
            local_models=(*ollama_models, *lm_models),
        )
