"""Isolated subprocess bridge for local CUDA OmniVoice neural TTS (zero venv pollution)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .lifecycle import ModelLifecycleManager
    from .models import HardwareSnapshot
    from .scheduler import WorkloadScheduler

_WORKER_SCRIPT = r"""
import io, json, os, sys, wave
import numpy as np
import torch
from huggingface_hub import snapshot_download
from omnivoice import OmniVoice

req = json.loads(sys.stdin.read())
model_id = req.get("model", "k2-fsa/OmniVoice")
text = req["text"]
voice = req.get("voice") or None
rate = float(req.get("rate", 1.0))
out_wav = req["out_wav"]
num_step = int(req.get("num_step", 24))

use_cuda = torch.cuda.is_available()
resolved = snapshot_download(model_id, local_files_only=True)
model = OmniVoice.from_pretrained(
    resolved,
    device_map="cuda:0" if use_cuda else "cpu",
    dtype=torch.float16 if use_cuda else torch.float32,
    load_asr=False,
)
try:
    audio_list = model.generate(text=text, speed=rate, instruct=voice, num_step=num_step)
    wav_arr = np.asarray(audio_list[0], dtype=np.float32).squeeze()
    wav_arr = np.clip(wav_arr, -1.0, 1.0)
    pcm16 = (wav_arr * 32767.0).astype("<i2")
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm16.tobytes())
finally:
    del model
    if use_cuda:
        torch.cuda.empty_cache()
print(json.dumps({"ok": True, "device": "cuda" if use_cuda else "cpu"}))
"""


def find_omnivoice_python() -> str:
    """Locate existing OmniVoice virtual environment Python executable."""
    candidates: list[Path] = []
    if env_py := os.environ.get("JARVIS_OMNIVOICE_PYTHON"):
        candidates.append(Path(env_py))
    home = Path.home()
    candidates.extend([
        home / "PROJECTS" / "OmniVoice" / ".venv" / ("Scripts" if sys.platform == "win32" else "bin") / ("python.exe" if sys.platform == "win32" else "python"),
        Path("E:/PROJECTS/OmniVoice/.venv/Scripts/python.exe"),
    ])
    for exe in candidates:
        if exe.is_file():
            return str(exe)
    return ""


def _check_headroom(
    *,
    scheduler: WorkloadScheduler | None,
    snapshot: HardwareSnapshot | None,
    min_ram_gb: float = 1.8,
    min_vram_total_mb: float = 5200.0,
) -> None:
    if scheduler is not None and not scheduler.can_run_background("omnivoice"):
        raise RuntimeError("active resource profile or concurrency limit disables OmniVoice")
    if snapshot is not None:
        if snapshot.memory.available_gb < min_ram_gb:
            raise RuntimeError(
                f"insufficient free RAM headroom for OmniVoice ({snapshot.memory.available_gb:.2f} GiB < {min_ram_gb:.1f} GiB)"
            )
        gpu = snapshot.primary_gpu
        if gpu is not None and gpu.total_vram_mb < min_vram_total_mb:
            raise RuntimeError(
                f"GPU VRAM too small for OmniVoice ({gpu.total_vram_mb:.0f} MiB < {min_vram_total_mb:.0f} MiB)"
            )


def synthesize_wav(
    text: str,
    *,
    voice: str = "",
    rate: float = 1.0,
    model_id: str = "k2-fsa/OmniVoice",
    python_exe: str | None = None,
    scheduler: WorkloadScheduler | None = None,
    snapshot: HardwareSnapshot | None = None,
    lifecycle: ModelLifecycleManager | None = None,
    timeout_s: float = 120.0,
) -> bytes:
    """Synthesize speech WAV bytes via isolated OmniVoice CUDA subprocess if headroom permits."""
    if not text.strip():
        raise ValueError("empty text")
    _check_headroom(scheduler=scheduler, snapshot=snapshot)

    exe = python_exe if python_exe is not None else find_omnivoice_python()
    if not exe or not Path(exe).is_file():
        raise RuntimeError("OmniVoice virtual environment not found")

    if lifecycle is not None:
        gpu = snapshot.primary_gpu if snapshot else None
        if gpu is None or gpu.free_vram_mb < 3500.0:
            lifecycle.evict_all_ollama(exclude="")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = Path(tf.name)

    payload = json.dumps({
        "model": model_id,
        "text": text,
        "voice": voice.strip() or "male, warm, natural",
        "rate": max(0.5, min(2.0, float(rate))),
        "out_wav": str(wav_path),
        "num_step": 24,
    })

    kwargs: dict[str, Any] = {}
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    try:
        res = subprocess.run(
            [exe, "-c", _WORKER_SCRIPT],
            input=payload,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            **kwargs,
        )
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "unknown error").strip()
            raise RuntimeError(f"OmniVoice worker failed: {err[-300:]}")
        data = wav_path.read_bytes()
        if len(data) <= 44:
            raise RuntimeError("OmniVoice worker produced an empty WAV file")
        return data
    finally:
        wav_path.unlink(missing_ok=True)
