"""Tests for runtime hardware monitoring and software/model discovery."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


def test_hardware_monitor_recovers_after_transient_nvml_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from jarvis.resources import scanner

    attempts = {"n": 0}

    def fake_sample_nvml() -> tuple[list, dict | None]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("transient NVML lock")
        from jarvis.resources.models import GpuInfo

        return (
            [
                GpuInfo(
                    index=0,
                    name="NVIDIA GeForce RTX 3050 6GB Laptop GPU",
                    vendor="nvidia",
                    total_vram_mb=6144.0,
                    used_vram_mb=256.0,
                    free_vram_mb=5888.0,
                    utilization_percent=12.0,
                    temp_c=45.0,
                    power_w=18.5,
                    driver_version="610.91",
                    compute_cap="8.6",
                    pstate="P2",
                    is_discrete=True,
                )
            ],
            None,
        )

    monkeypatch.setattr(scanner, "_probe_nvidia_gpus", fake_sample_nvml)
    monkeypatch.setattr(scanner, "_nvml_retry_backoff_s", lambda: 0.0)
    monkeypatch.setattr(scanner, "_probe_cpu_model", lambda: "13th Gen Intel(R) Core(TM) i5-13420H")

    mon = scanner.HardwareMonitor()
    first = mon.sample()
    assert first.gpus == ()
    assert attempts["n"] == 1

    # Second sample must retry rather than permanently disabling NVML monitoring.
    second = mon.sample()
    assert len(second.gpus) == 1
    assert second.gpus[0].name == "NVIDIA GeForce RTX 3050 6GB Laptop GPU"
    assert second.gpus[0].free_vram_mb == 5888.0
    assert attempts["n"] == 2


def test_hardware_monitor_collects_cpu_ram_disks_battery_and_apis(monkeypatch: pytest.MonkeyPatch) -> None:
    from jarvis.resources import scanner
    from jarvis.resources.models import GpuInfo

    monkeypatch.setattr(
        scanner,
        "_probe_nvidia_gpus",
        lambda: (
            [
                GpuInfo(
                    index=0,
                    name="NVIDIA GeForce RTX 3050 6GB Laptop GPU",
                    vendor="nvidia",
                    total_vram_mb=6144.0,
                    used_vram_mb=300.0,
                    free_vram_mb=5844.0,
                    utilization_percent=5.0,
                    temp_c=42.0,
                    power_w=5.0,
                    driver_version="610.91",
                    compute_cap="8.6",
                    pstate="P8",
                    is_discrete=True,
                )
            ],
            None,
        ),
    )
    monkeypatch.setattr(scanner, "_probe_cpu_model", lambda: "Intel Core i5-13420H")
    monkeypatch.setattr(scanner, "_detect_acceleration_apis", lambda: ("cuda", "directml", "vulkan", "opencl"))

    fake_vm = SimpleNamespace(
        total=16 * 1024**3,
        available=3 * 1024**3,
        used=13 * 1024**3,
        percent=81.2,
    )
    fake_swap = SimpleNamespace(total=16 * 1024**3, used=4 * 1024**3, percent=25.0)
    monkeypatch.setattr(scanner.psutil, "virtual_memory", lambda: fake_vm)
    monkeypatch.setattr(scanner.psutil, "swap_memory", lambda: fake_swap)
    monkeypatch.setattr(scanner.psutil, "cpu_percent", lambda interval=None: 27.5)
    monkeypatch.setattr(scanner.psutil, "cpu_count", lambda logical=True: 12 if logical else 8)
    monkeypatch.setattr(scanner.psutil, "cpu_freq", lambda: SimpleNamespace(current=2100.0, max=2100.0))
    monkeypatch.setattr(scanner.psutil, "sensors_battery", lambda: SimpleNamespace(percent=100, power_plugged=True))

    part_c = SimpleNamespace(mountpoint="C:\\", fstype="NTFS", opts="rw,fixed")
    part_e = SimpleNamespace(mountpoint="E:\\", fstype="NTFS", opts="rw,fixed")
    monkeypatch.setattr(scanner.psutil, "disk_partitions", lambda all=False: [part_c, part_e])

    def fake_disk_usage(mount: str) -> SimpleNamespace:
        if mount.startswith("C"):
            return SimpleNamespace(total=426 * 1024**3, free=30 * 1024**3, percent=92.9)
        return SimpleNamespace(total=50 * 1024**3, free=29 * 1024**3, percent=42.0)

    monkeypatch.setattr(scanner.psutil, "disk_usage", fake_disk_usage)
    monkeypatch.setattr(scanner, "_top_processes", lambda limit=6: ({"name": "python", "mem_mb": 120, "cpu_percent": 1.2, "count": 1},))

    snap = scanner.HardwareMonitor().sample()
    assert snap.cpu.physical_cores == 8
    assert snap.cpu.logical_threads == 12
    assert snap.memory.available_gb == 3.0
    assert snap.memory.swap_used_gb == 4.0
    assert snap.primary_gpu is not None
    assert snap.primary_gpu.total_vram_mb == 6144.0
    assert snap.battery is not None and snap.battery.plugged is True
    assert [d.mount for d in snap.disks] == ["C:\\", "E:\\"]
    assert "cuda" in snap.acceleration_apis
    assert "vulkan" in snap.acceleration_apis


def test_runtime_scanner_discovers_ollama_models_cuda_dlls_and_estimates_fit(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jarvis.resources import scanner

    # Fake Ollama cuda_v12 DLL dir
    cuda_dir = tmp_path / "Ollama" / "lib" / "ollama" / "cuda_v12"
    cuda_dir.mkdir(parents=True)
    for dll in ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"):
        (cuda_dir / dll).write_bytes(b"0")

    monkeypatch.setattr(scanner, "discover_ollama_cuda_dirs", lambda: [str(cuda_dir)])
    monkeypatch.setattr(scanner, "_detect_winrt_ocr_langs", lambda: ("en-GB", "en-US"))
    monkeypatch.setattr(scanner, "_detect_omnivoice_env", lambda: (r"C:\OmniVoice\.venv\Scripts\python.exe", True))
    monkeypatch.setattr(scanner.shutil, "which", lambda cmd: f"C:\\bin\\{cmd}.exe" if cmd in ("ffmpeg", "git") else None)

    tags_payload = {
        "models": [
            {"name": "qwen3.5:4b", "size": int(3.32 * 1024**3)},
            {"name": "qwen3.5:9b", "size": int(6.55 * 1024**3)},
            {"name": "bge-m3:latest", "size": int(1.16 * 1024**3)},
            {"name": "minimax-m3:cloud", "size": 0},
        ]
    }
    ps_payload = {
        "models": [
            {"name": "qwen3.5:4b", "size": 3140485120, "size_vram": 3140485120, "context_length": 4096}
        ]
    }
    show_payloads = {
        "qwen3.5:4b": {
            "capabilities": ["completion", "vision", "tools", "thinking"],
            "model_info": {"qwen35.context_length": 262144},
            "details": {"parameter_size": "4.2B", "quantization_level": "Q4_K_M"},
        },
        "qwen3.5:9b": {
            "capabilities": ["completion", "vision", "tools", "thinking"],
            "model_info": {"qwen35.context_length": 262144},
            "details": {"parameter_size": "9.0B", "quantization_level": "Q4_K_M"},
        },
        "bge-m3:latest": {
            "capabilities": ["embedding"],
            "model_info": {"bert.context_length": 8192},
            "details": {"parameter_size": "566.70M", "quantization_level": "F16"},
        },
        "minimax-m3:cloud": {"capabilities": ["completion"], "model_info": {}, "details": {}},
    }

    def fake_http_json(url: str, payload: dict | None = None, timeout_s: float = 2.5):
        if url.endswith("/api/version"):
            return {"version": "0.40.18"}
        if url.endswith("/api/tags"):
            return tags_payload
        if url.endswith("/api/ps"):
            return ps_payload
        if url.endswith("/api/show") and payload:
            return show_payloads[payload["model"]]
        raise RuntimeError(f"unexpected url: {url}")

    monkeypatch.setattr(scanner, "_http_json", fake_http_json)

    rs = scanner.RuntimeScanner(vram_total_mb=6144.0)
    inv = rs.scan()

    assert inv.ollama_running is True
    assert inv.ollama_version == "0.40.18"
    assert inv.ollama_cuda_dirs == (str(cuda_dir),)
    assert inv.omnivoice_cuda is True
    assert inv.winrt_ocr_langs == ("en-GB", "en-US")

    by_name = {m.name: m for m in inv.local_models}
    assert by_name["qwen3.5:4b"].fits_vram is True
    assert by_name["qwen3.5:4b"].loaded is True
    assert by_name["qwen3.5:4b"].active_vram_mb > 2900.0
    assert by_name["qwen3.5:9b"].fits_vram is False
    assert by_name["qwen3.5:9b"].estimated_ram_spill_mb > 0.0
    assert by_name["bge-m3:latest"].fits_vram is True
    assert by_name["bge-m3:latest"].capabilities == ("embedding",)
    assert by_name["minimax-m3:cloud"].is_cloud_proxy is True

    # Ensure zero secrets or API keys leak into inventory dict
    serial = json.dumps(inv.to_dict()).lower()
    assert "api_key" not in serial
    assert "token" not in serial
