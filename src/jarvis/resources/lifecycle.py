"""Local model lifecycle manager: VRAM admission guard, context capping, and GPU leases."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sys
import threading
import urllib.request
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import Any

from .models import AdmissionDecision, HardwareSnapshot, LocalModelInfo
from .scanner import OLLAMA_DEFAULT_URL, discover_ollama_cuda_dirs

log = logging.getLogger(__name__)

_DLL_HANDLES: list[Any] = []
_DLL_LOCK = threading.Lock()
_CONFIGURED_DIRS: set[str] = set()

MAX_CTX_6GB_VRAM = 4096
MAX_CTX_SMART_6GB_VRAM = 8192


def configure_cuda_env(dll_dirs: Sequence[str] | None = None) -> list[str]:
    """Safely register Ollama CUDA 12 DLL directories once for CTranslate2 CUDA inference.

    Does not touch other Python environments or virtualenvs. Returns registered directories.
    """
    if sys.platform != "win32":
        return []
    dirs = list(dll_dirs) if dll_dirs is not None else discover_ollama_cuda_dirs()
    registered: list[str] = []
    with _DLL_LOCK:
        for raw in dirs:
            path = str(Path(raw))
            if not Path(path).is_dir():
                continue
            if path not in _CONFIGURED_DIRS:
                if hasattr(os, "add_dll_directory"):
                    try:
                        _DLL_HANDLES.append(os.add_dll_directory(path))
                    except OSError:
                        continue
                cur_path = os.environ.get("PATH", "")
                if path not in cur_path.split(os.pathsep):
                    os.environ["PATH"] = f"{path}{os.pathsep}{cur_path}" if cur_path else path
                _CONFIGURED_DIRS.add(path)
            registered.append(path)
    return registered


def evict_ollama_model(model: str, base_url: str = OLLAMA_DEFAULT_URL, timeout_s: float = 5.0) -> bool:
    """Unload an Ollama runner immediately (`keep_alive: 0`) to reclaim VRAM and system RAM."""
    if not model:
        return False
    url = f"{base_url.rstrip('/')}/api/generate"
    body = json.dumps({"model": model, "prompt": "", "keep_alive": 0}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s):
            return True
    except Exception as exc:  # noqa: BLE001
        log.debug("failed to evict Ollama model %s: %s", model, exc)
        return False


def _query_ollama_residents(base_url: str = OLLAMA_DEFAULT_URL) -> tuple[LocalModelInfo, ...]:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/api/ps", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out: list[LocalModelInfo] = []
        for item in data.get("models") or []:
            out.append(
                LocalModelInfo(
                    name=str(item.get("name") or ""),
                    provider="ollama",
                    size_gb=round(float(item.get("size", 0)) / (1024**3), 2),
                    loaded=True,
                    active_vram_mb=round(float(item.get("size_vram", 0)) / (1024**2), 1),
                    fits_vram=True,
                )
            )
        return tuple(out)
    except Exception:  # noqa: BLE001
        return ()


class ModelLifecycleManager:
    """Controls safe loading, context capping, and mutual exclusion of GPU-heavy models."""

    def __init__(
        self,
        *,
        evict_fn: Callable[[str], bool] | None = None,
        resident_fn: Callable[[], tuple[LocalModelInfo, ...]] | None = None,
        ram_reserve_gb: float = 1.5,
        vram_buffer_mb: float = 512.0,
    ) -> None:
        self._evict_fn = evict_fn or evict_ollama_model
        self._resident_fn = resident_fn or _query_ollama_residents
        self.ram_reserve_gb = ram_reserve_gb
        self.vram_buffer_mb = vram_buffer_mb
        self._gpu_lock = asyncio.Lock()
        self.active_gpu_owner: str | None = None

    def bound_num_ctx(self, snapshot: HardwareSnapshot, requested_ctx: int | None = None) -> int:
        """Return safe num_ctx tailored to GPU VRAM (prevents 256K context host-RAM spillover)."""
        gpu = snapshot.primary_gpu
        if gpu is None:
            cap = 2048
        elif gpu.total_vram_mb <= 6656.0:
            cap = MAX_CTX_6GB_VRAM
        elif gpu.total_vram_mb <= 10240.0:
            cap = MAX_CTX_SMART_6GB_VRAM
        else:
            cap = 16384
        if requested_ctx is None or requested_ctx <= 0:
            return cap
        return min(int(requested_ctx), cap)

    def evaluate_llm_load(
        self,
        model: LocalModelInfo,
        snapshot: HardwareSnapshot,
        *,
        resident_models: Sequence[LocalModelInfo] = (),
        requested_num_ctx: int | None = None,
    ) -> AdmissionDecision:
        """Check whether loading `model` safely fits live VRAM and RAM without crashing Windows."""
        if model.is_cloud_proxy:
            return AdmissionDecision(
                allowed=True,
                reason="Cloud proxy requires no local GPU memory",
                model=model.name,
                num_ctx=requested_num_ctx or 8192,
                device="cloud",
            )

        num_ctx = self.bound_num_ctx(snapshot, requested_num_ctx)
        gpu = snapshot.primary_gpu
        if gpu is None:
            safe_ram_mb = max(0.0, (snapshot.memory.available_gb - self.ram_reserve_gb) * 1024.0)
            est_ram_mb = model.size_gb * 1024.0 * 1.1
            if est_ram_mb > safe_ram_mb:
                return AdmissionDecision(
                    allowed=False,
                    reason=f"Insufficient host RAM for {model.name} without GPU (~{est_ram_mb:.0f} MiB > {safe_ram_mb:.0f} MiB safe)",
                    model=model.name,
                    num_ctx=num_ctx,
                    device="cpu",
                    fallback_provider="cloud",
                )
            return AdmissionDecision(True, "Fits available CPU RAM", model.name, num_ctx, device="cpu")

        safe_vram_mb = max(0.0, gpu.total_vram_mb - self.vram_buffer_mb)
        safe_ram_mb = max(0.0, (snapshot.memory.available_gb - self.ram_reserve_gb) * 1024.0)
        needed_mb = model.estimated_vram_mb or (model.size_gb * 1024.0)
        spill_mb = model.estimated_ram_spill_mb or max(0.0, needed_mb - safe_vram_mb)

        # Explicitly reject models too large for GPU VRAM when host RAM headroom cannot absorb spill.
        if not model.fits_vram or needed_mb > safe_vram_mb or spill_mb > safe_ram_mb * 0.7:
            return AdmissionDecision(
                allowed=False,
                reason=(
                    f"{model.name} exceeds safe 6GB VRAM/RAM budget "
                    f"(est {needed_mb:.0f} MiB > {safe_vram_mb:.0f} MiB GPU headroom, "
                    f"free RAM {snapshot.memory.available_gb:.2f} GiB)"
                ),
                model=model.name,
                num_ctx=num_ctx,
                device="cuda",
                fallback_model="qwen3.5:4b" if model.name != "qwen3.5:4b" else None,
                fallback_provider="cloud",
            )

        already_loaded = any(r.name == model.name and r.loaded for r in resident_models)
        evict_list: list[str] = []
        if not already_loaded:
            other_vram = sum(r.active_vram_mb for r in resident_models if r.name != model.name)
            if needed_mb > max(0.0, gpu.free_vram_mb - 256.0) and other_vram > 0:
                for r in resident_models:
                    if r.name != model.name:
                        evict_list.append(r.name)

        return AdmissionDecision(
            allowed=True,
            reason="Fits VRAM cleanly with bounded context",
            model=model.name,
            num_ctx=num_ctx,
            device="cuda",
            evict_models=tuple(evict_list),
        )

    def evict_all_ollama(self, exclude: str = "") -> list[str]:
        evicted: list[str] = []
        for mod in self._resident_fn():
            if mod.name and mod.name != exclude and self._evict_fn(mod.name):
                evicted.append(mod.name)
        return evicted

    @contextlib.asynccontextmanager
    async def gpu_lease(
        self,
        owner: str,
        *,
        required_vram_mb: float,
        snapshot: HardwareSnapshot | None = None,
    ) -> AsyncIterator[None]:
        """Serialize heavy GPU workloads (OmniVoice / Whisper / local LLM) and evict conflicts cleanly."""
        async with self._gpu_lock:
            gpu = snapshot.primary_gpu if snapshot else None
            free_mb = gpu.free_vram_mb if gpu else 0.0
            if gpu is None or free_mb < required_vram_mb + 256.0:
                await asyncio.to_thread(self.evict_all_ollama, "")
            self.active_gpu_owner = owner
            try:
                yield
            finally:
                self.active_gpu_owner = None
