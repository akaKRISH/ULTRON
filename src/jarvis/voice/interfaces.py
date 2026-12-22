"""Modular interfaces and immutable configuration dataclasses for the voice subsystem."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Literal, Protocol

VoiceState = Literal["idle", "wake", "listening", "processing", "speaking", "error"]
DeviceKind = Literal["input", "output"]
VoiceControlAction = Literal["stop_speaking", "cancel_task", "stop", "none"]


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Normalised microphone or speaker descriptor safe to serialise to UI."""

    id: str
    name: str
    kind: DeviceKind
    index: int
    is_default: bool = False
    channels: int = 1
    sample_rate: float = 16000.0
    host_api: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "index": self.index,
            "is_default": self.is_default,
            "channels": self.channels,
            "sample_rate": self.sample_rate,
            "host_api": self.host_api,
        }


@dataclass(frozen=True)
class VoiceConfig:
    """Configuration snapshot governing wake, PTT, STT, TTS, and barge-in."""

    wake_enabled: bool = True
    wake_word: str = "Hey Jarvis"
    wake_sensitivity: float = 0.5
    wake_aliases: tuple[str, ...] = ()
    input_device: str = ""
    output_device: str = ""
    tts_engine: str = "system"
    tts_voice: str = ""
    tts_cloud_model: str = ""
    tts_cloud_voice: str = ""
    tts_rate: float = 1.0
    barge_in: bool = True
    browser_tts_fallback: bool = False
    speak_replies: bool = True
    listen_window_s: float = 12.0
    listen_pause_s: float = 1.6


class VADProtocol(Protocol):
    """Replaceable voice-activity detector."""

    def is_speech(self, pcm_frame: Any, sample_rate: int = 16000) -> bool: ...

    def reset(self) -> None: ...


class STTProtocol(Protocol):
    """Replaceable speech-to-text transcriber."""

    def transcribe(self, pcm: Any, sample_rate: int = 16000) -> str: ...


class TTSBackendProtocol(Protocol):
    """Replaceable interruptible TTS playback backend."""

    @property
    def generation(self) -> int: ...

    def enqueue(self, text: str, config: VoiceConfig, *, generation: int | None = None) -> int: ...

    def stop(self) -> int: ...


class WakeWordProtocol(Protocol):
    """Replaceable continuous wake-word & PTT capture backend."""

    def apply_config(self, config: VoiceConfig) -> None: ...

    def start_ptt(self) -> bool: ...

    def stop_ptt(self) -> bool: ...

    def cancel_listen(self) -> None: ...

    def stop(self) -> None: ...


SpeakChunkFn = Any  # Callable[[str, VoiceConfig, threading.Event, int], None]
_KEEP_IMPORT = threading.Event
