"""Tests for local hardware-accelerated Whisper, Windows WinRT OCR, and isolated OmniVoice worker."""

from __future__ import annotations

import io
import sys
import wave
from unittest.mock import MagicMock

import pytest


def test_load_stt_uses_cuda_with_ollama_dlls_and_falls_back_to_cpu(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import faster_whisper

    from jarvis import wake

    calls: list[dict] = []
    dll_configured: list[bool] = []

    monkeypatch.setattr(wake, "STT_DIR", tmp_path / "stt")
    monkeypatch.setattr(wake, "_configure_whisper_cuda_dlls", lambda: dll_configured.append(True) or ["C:\\Ollama\\cuda_v12"])
    monkeypatch.setattr(wake, "_cuda_device_count", lambda: 1)

    class FakeWhisperModel:
        def __init__(self, model_size_or_path, **kwargs):
            calls.append({"model": model_size_or_path, **kwargs})
            if kwargs.get("device") == "cuda":
                raise RuntimeError("simulated CUDA init failure")

    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeWhisperModel)

    model = wake.load_stt("small.en", device="auto")
    assert model is not None
    assert dll_configured == [True]
    assert len(calls) == 2
    assert calls[0]["device"] == "cuda"
    assert calls[0]["compute_type"] == "int8_float16"
    assert calls[1]["device"] == "cpu"
    assert calls[1]["compute_type"] == "int8"


def test_load_stt_prefers_existing_cache_over_downloading(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import faster_whisper

    from jarvis import wake

    local_snap = tmp_path / "whisper_cache" / "models--Systran--faster-whisper-small.en" / "snapshots" / "abc123"
    local_snap.mkdir(parents=True)
    (local_snap / "model.bin").write_bytes(b"weights")

    calls: list[dict] = []

    class FakeWhisperModel:
        def __init__(self, model_size_or_path, **kwargs):
            calls.append({"model": model_size_or_path, **kwargs})

    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeWhisperModel)
    monkeypatch.setattr(wake, "_find_cached_whisper_dir", lambda name: local_snap if name == "small.en" else None)
    monkeypatch.setattr(wake, "_cuda_device_count", lambda: 0)

    wake.load_stt("small.en", device="cpu")
    assert calls[0]["model"] == str(local_snap)
    assert calls[0]["local_files_only"] is True


def test_ocr_local_prefers_winrt_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    from jarvis import vision

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(vision, "_ocr_winrt", lambda img: "JARVIS RESOURCE ENGINE 2026")
    out = vision.ocr_local(b"fake-png-bytes")
    assert out == "JARVIS RESOURCE ENGINE 2026"


def test_speech_synthesizes_via_omnivoice_worker_and_falls_back_when_gated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jarvis import speech

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x00\x00" * 100)
    fake_wav = buf.getvalue()

    monkeypatch.setattr(speech, "_synthesize_omnivoice", lambda text, voice="", rate=1.0: fake_wav)
    settings = {"privacy_mode": "local", "voice": {"tts_engine": "omnivoice"}}
    wav = speech.synthesize("Systems nominal.", "omnivoice", settings, rate=1.1)
    assert wav == fake_wav

    # If OmniVoice is gated/unavailable in low-resource mode, fallback must raise cleanly after chain or hit edge_tts
    monkeypatch.setattr(
        speech,
        "_synthesize_omnivoice",
        MagicMock(side_effect=RuntimeError("insufficient VRAM for OmniVoice")),
    )
    monkeypatch.setattr(speech, "_synthesize_edge_tts", lambda text, voice="", rate=1.0: fake_wav)
    fb = speech.synthesize("Fallback check.", "omnivoice", {"privacy_mode": "hybrid"}, rate=1.0)
    assert fb == fake_wav


def test_omnivoice_bridge_respects_resource_manager_gate(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from jarvis.resources import omnivoice_bridge
    from jarvis.resources.models import BatteryInfo, CpuInfo, GpuInfo, HardwareSnapshot, MemoryInfo
    from jarvis.resources.profiles import ProfileEngine
    from jarvis.resources.scheduler import WorkloadScheduler

    fake_py = tmp_path / "python.exe"
    fake_py.write_bytes(b"")
    sched = WorkloadScheduler(ProfileEngine())

    low_snap = HardwareSnapshot(
        timestamp="t",
        os_name="Windows",
        os_version="11",
        cpu=CpuInfo("i5", "x64", 8, 12, 40.0),
        memory=MemoryInfo(15.64, 1.0, 14.64, 93.6),
        gpus=(GpuInfo(0, "RTX 3050", "nvidia", 6144.0, 200.0, 5944.0, 0.0),),
        battery=BatteryInfo(True, True, 100.0),
    )
    sched.update(low_snap)

    with pytest.raises(RuntimeError, match="headroom|low_resource|profile"):
        omnivoice_bridge.synthesize_wav(
            "Hello world",
            python_exe=str(fake_py),
            scheduler=sched,
            snapshot=low_snap,
        )


def test_load_stt_falls_back_to_cpu_when_headroom_tight(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import faster_whisper

    from jarvis import wake

    calls: list[dict] = []

    class FakeWhisperModel:
        def __init__(self, model_size_or_path, **kwargs):
            calls.append({"model": model_size_or_path, **kwargs})

    monkeypatch.setattr(wake, "STT_DIR", tmp_path / "stt")
    monkeypatch.setattr(wake, "_cuda_device_count", lambda: 1)
    monkeypatch.setattr(wake, "_has_whisper_cuda_headroom", lambda: False)
    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeWhisperModel)

    model = wake.load_stt("small.en", device="auto")
    assert model is not None
    assert len(calls) == 1
    assert calls[0]["device"] == "cpu"
    assert calls[0]["compute_type"] == "int8"


def test_speech_omnivoice_reuses_hub_resource_manager_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from jarvis import speech
    from jarvis.resources import omnivoice_bridge
    from jarvis.tools import context as tool_context

    seen: dict[str, object] = {}
    fake_rm = SimpleNamespace(
        sample_hardware=lambda: "snap-from-hub",
        scheduler="sched-from-hub",
        lifecycle="lifecycle-from-hub",
    )
    monkeypatch.setattr(tool_context, "_hub", SimpleNamespace(rm=fake_rm), raising=False)

    def fake_synth(text, *, voice="", rate=1.0, scheduler=None, snapshot=None, lifecycle=None, **_kw):
        seen["scheduler"] = scheduler
        seen["snapshot"] = snapshot
        seen["lifecycle"] = lifecycle
        raise RuntimeError("insufficient headroom")

    monkeypatch.setattr(omnivoice_bridge, "synthesize_wav", fake_synth)

    with pytest.raises(RuntimeError, match="insufficient headroom"):
        speech._synthesize_omnivoice("Test voice", voice="male", rate=1.1)

    assert seen["scheduler"] == "sched-from-hub"
    assert seen["snapshot"] == "snap-from-hub"
    assert seen["lifecycle"] == "lifecycle-from-hub"

