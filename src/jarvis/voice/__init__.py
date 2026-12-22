"""Modular voice interaction subsystem for JARVIS."""

from .devices import is_device_disconnect_error, list_audio_devices, resolve_device_index
from .interfaces import (
    AudioDeviceInfo,
    DeviceKind,
    STTProtocol,
    TTSBackendProtocol,
    VADProtocol,
    VoiceConfig,
    VoiceControlAction,
    VoiceState,
    WakeWordProtocol,
)
from .player import InterruptiblePlayer, play_wav_bytes
from .session import VoiceSessionManager, classify_voice_control
from .vad import BargeInDetector, EnergyVAD, SileroOnnxVAD, VADResult, frame_rms

__all__ = [
    "AudioDeviceInfo",
    "BargeInDetector",
    "DeviceKind",
    "EnergyVAD",
    "InterruptiblePlayer",
    "STTProtocol",
    "SileroOnnxVAD",
    "TTSBackendProtocol",
    "VADProtocol",
    "VADResult",
    "VoiceConfig",
    "VoiceControlAction",
    "VoiceSessionManager",
    "VoiceState",
    "WakeWordProtocol",
    "classify_voice_control",
    "frame_rms",
    "is_device_disconnect_error",
    "list_audio_devices",
    "play_wav_bytes",
    "resolve_device_index",
]
