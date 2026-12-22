"""Audible acknowledgement when Jarvis wakes: a short two-note chime, and a spoken reply in a chosen voice."""

from __future__ import annotations

import io
import logging
import math
import struct
import threading
import wave
from typing import Any

from . import host

log = logging.getLogger(__name__)

# Windows keeps its newer voices (George, Ravi, …) in a second registry category that classic SAPI
# does not list by default; both are searched.
_CATEGORIES = (
    r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices",
    r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices",
)
# Windows names first, then the macOS ones; a system only ever has one family installed.
PREFERRED_MALE = ("George", "Ravi", "David", "Mark", "James", "Guy", "Ryan",
                  "Daniel", "Alex", "Oliver", "Arthur", "Aaron", "Tom", "Fred")

_speak_lock = threading.Lock()
_abort_lock = threading.Lock()
_active_abort: threading.Event | None = None
_chime_lock = threading.Lock()
_chime: bytes | None = None
_voices_cache: list[dict[str, str]] | None = None


def _build_chime() -> bytes:
    """Two rising sine notes with a soft envelope, rendered once as an in-memory WAV."""
    rate = 22050
    samples: list[int] = []
    for freq, seconds in ((880.0, 0.07), (1318.5, 0.13)):
        n = int(rate * seconds)
        for i in range(n):
            envelope = min(1.0, i / (rate * 0.008)) * (1.0 - i / n) ** 1.5
            samples.append(int(32767 * 0.35 * envelope * math.sin(2 * math.pi * freq * i / rate)))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buffer.getvalue()


def _tokens() -> list[Any]:
    import win32com.client

    found = []
    for category_id in _CATEGORIES:
        try:
            category = win32com.client.Dispatch("SAPI.SpObjectTokenCategory")
            category.SetId(category_id, False)
            tokens = category.EnumerateTokens()
            found.extend(tokens.Item(i) for i in range(tokens.Count))
        except Exception:
            log.debug("voice category unavailable: %s", category_id, exc_info=True)
    return found


def _describe(token: Any) -> dict[str, str]:
    def attr(name: str) -> str:
        try:
            return str(token.GetAttribute(name))
        except Exception:  # noqa: BLE001 - voices omit attributes freely; a missing one is not an error
            return ""

    return {"name": str(token.GetDescription()), "gender": attr("Gender").lower(), "language": attr("Language")}


def list_voices() -> list[dict[str, str]]:
    """Installed English voices, de-duplicated by name. Blocking (COM); cached after the first call."""
    global _voices_cache
    if _voices_cache is not None:
        return _voices_cache
    if not host.IS_WINDOWS:
        try:
            _voices_cache = host.mac.list_voices() if host.IS_MAC else []
        except Exception:
            log.debug("could not list voices", exc_info=True)
            _voices_cache = []
        return _voices_cache
    import pythoncom

    pythoncom.CoInitialize()
    try:
        seen: dict[str, dict[str, str]] = {}
        for token in _tokens():
            info = _describe(token)
            # Language is a hex LCID; the low byte 0x09 is English.
            codes = [c for c in info["language"].split(";") if c]
            if codes and not any(int(c, 16) & 0xFF == 0x09 for c in codes):
                continue
            seen.setdefault(info["name"], info)
        _voices_cache = sorted(seen.values(), key=lambda v: (v["gender"] != "male", v["name"]))
    except Exception:
        log.debug("could not list voices", exc_info=True)
        _voices_cache = []
    finally:
        pythoncom.CoUninitialize()
    return _voices_cache


def default_voice() -> str:
    """The first installed male English voice, by preference order; otherwise whatever exists."""
    voices = list_voices()
    males = [v["name"] for v in voices if v["gender"] == "male"]
    for wanted in PREFERRED_MALE:
        for name in males:
            if wanted.lower() in name.lower():
                return name
    return males[0] if males else (voices[0]["name"] if voices else "")


def stop() -> None:
    """Stop any in-progress acknowledgement or system speech immediately."""
    with _abort_lock:
        ev = _active_abort
    if ev is not None:
        ev.set()
    host.stop_playback()


def _speak_windows(text: str, voice_name: str, rate: float, abort: threading.Event) -> None:
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    try:
        voice = win32com.client.Dispatch("SAPI.SpVoice")
        wanted = voice_name or default_voice()
        if wanted:
            for token in _tokens():
                if str(token.GetDescription()) == wanted:
                    voice.Voice = token
                    break
        clamped = max(0.5, min(2.0, float(rate)))
        voice.Rate = max(-10, min(10, round((clamped - 1.0) * 10)))
        if abort.is_set():
            return
        voice.Speak(text, 1)  # SVSFAsync: allows sub-50ms cancellation on the same COM thread
        while not voice.WaitUntilDone(40):
            if abort.is_set():
                voice.Speak("", 2)  # SVSFPurgeBeforeSpeak
                break
    finally:
        pythoncom.CoUninitialize()


def _run_speak_locked(text: str, voice_name: str, rate: float, abort_event: threading.Event | None) -> None:
    global _active_abort
    abort = abort_event or threading.Event()
    with _abort_lock:
        _active_abort = abort
    try:
        if abort.is_set():
            return
        if not host.IS_WINDOWS:
            if host.IS_MAC:
                host.mac.speak(text, voice_name or default_voice(), rate=rate, abort_event=abort)
            return
        _speak_windows(text, voice_name, rate, abort)
    except Exception:
        log.debug("spoken reply failed", exc_info=True)
    finally:
        with _abort_lock:
            if _active_abort is abort:
                _active_abort = None
        _speak_lock.release()


def speak_sync(
    text: str,
    voice_name: str = "",
    rate: float = 1.0,
    abort_event: threading.Event | None = None,
) -> None:
    """Speak synchronously with optional cancellation and speaking-rate control."""
    if not text.strip():
        return
    if not _speak_lock.acquire(timeout=1.0):
        return
    _run_speak_locked(text, voice_name, rate, abort_event)


def _say(text: str, voice_name: str, rate: float = 1.0) -> None:
    if not _speak_lock.acquire(blocking=False):
        return  # already speaking; do not stack replies
    _run_speak_locked(text, voice_name, rate, None)


def _ring() -> None:
    global _chime
    if not _chime_lock.acquire(blocking=False):
        return
    try:
        if _chime is None:
            _chime = _build_chime()
        host.play_wav(_chime)
    except Exception:
        log.debug("chime failed", exc_info=True)
    finally:
        _chime_lock.release()


def chime() -> None:
    """Play the wake chime without blocking the caller."""
    threading.Thread(target=_ring, name="jarvis-chime", daemon=True).start()


def speak(text: str, voice_name: str = "", rate: float = 1.0) -> None:
    """Say a short phrase in the chosen (or default male) voice without blocking the caller."""
    if text.strip():
        threading.Thread(target=_say, args=(text[:300], voice_name, rate), name="jarvis-speak", daemon=True).start()
