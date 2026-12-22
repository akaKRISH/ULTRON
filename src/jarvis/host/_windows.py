"""Windows implementations of the simple host primitives (pywin32, winsound, user32)."""

from __future__ import annotations

import ctypes
import os
import time
from typing import Any

from ..errors import ToolError


def open_target(target: str) -> None:
    os.startfile(target)  # the caller validated the target


def _clip_open() -> Any:
    import win32clipboard

    for _ in range(5):
        try:
            win32clipboard.OpenClipboard()
            return win32clipboard
        except win32clipboard.error:
            time.sleep(0.05)
    raise ToolError("The clipboard is busy. Try again.")


def clipboard_get() -> str | None:
    clip = _clip_open()
    try:
        if not clip.IsClipboardFormatAvailable(clip.CF_UNICODETEXT):
            return None
        return str(clip.GetClipboardData(clip.CF_UNICODETEXT))
    finally:
        clip.CloseClipboard()


def clipboard_set(text: str) -> None:
    clip = _clip_open()
    try:
        clip.EmptyClipboard()
        clip.SetClipboardData(clip.CF_UNICODETEXT, text)
    finally:
        clip.CloseClipboard()


def _wav_duration_s(wav: bytes) -> float:
    import io
    import wave

    try:
        with wave.open(io.BytesIO(wav), "rb") as w:
            rate = w.getframerate() or 22050
            return w.getnframes() / float(rate)
    except Exception:  # noqa: BLE001
        return 0.0


def play_wav(wav: bytes, abort_event: Any = None) -> None:
    import winsound

    if abort_event is None:
        winsound.PlaySound(wav, winsound.SND_MEMORY | winsound.SND_NODEFAULT)
        return
    if abort_event.is_set():
        return
    duration = _wav_duration_s(wav)
    if duration <= 0.0:
        winsound.PlaySound(wav, winsound.SND_MEMORY | winsound.SND_NODEFAULT)
        return
    winsound.PlaySound(wav, winsound.SND_MEMORY | winsound.SND_NODEFAULT | winsound.SND_ASYNC)
    deadline = time.monotonic() + duration + 0.05
    while time.monotonic() < deadline:
        if abort_event.is_set():
            winsound.PlaySound(None, 0)
            return
        time.sleep(0.025)


def stop_playback() -> None:
    import winsound

    winsound.PlaySound(None, 0)


def beep(freq: int, ms: int) -> None:
    import winsound

    winsound.Beep(freq, ms)


def lock_screen() -> None:
    if not ctypes.windll.user32.LockWorkStation():
        raise ToolError("Windows refused to lock the workstation.")


def foreground_app() -> dict[str, Any] | None:
    import psutil

    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return None
    buf = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(hwnd, buf, 512)
    pid = ctypes.c_ulong(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    try:
        process = psutil.Process(pid.value).name()
    except (psutil.Error, OSError):
        process = ""
    return {"title": buf.value, "process": process, "pid": int(pid.value)}
