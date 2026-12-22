"""Interruptible, device-selectable, sentence-chunked TTS playback engine."""

from __future__ import annotations

import io
import logging
import queue
import threading
import wave
from collections.abc import Callable
from typing import Any

from .. import ack, host, speech
from .devices import is_device_disconnect_error, resolve_device_index
from .interfaces import VoiceConfig

log = logging.getLogger(__name__)


def _decode_pcm_wav(wav: bytes) -> tuple[Any, int, int] | None:
    """Decode standard 16-bit PCM WAV bytes into int16 array (frames, channels)."""
    import numpy as np

    try:
        with wave.open(io.BytesIO(wav), "rb") as w:
            channels = w.getnchannels()
            width = w.getsampwidth()
            rate = w.getframerate()
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        return None
    if width != 2 or channels < 1 or rate <= 0:
        return None
    samples = np.frombuffer(raw, dtype="<i2")
    usable = (len(samples) // channels) * channels
    if usable <= 0:
        return None
    return samples[:usable].reshape(-1, channels), rate, channels


def _stream_chunks(
    sd: Any,
    samples: Any,
    rate: int,
    channels: int,
    device: int | None,
    block_ms: int,
    abort_event: threading.Event | None,
    on_stream: Callable[[Any], None] | None = None,
) -> None:
    chunk_frames = max(128, int(rate * max(10, block_ms) / 1000))
    with sd.OutputStream(samplerate=rate, channels=channels, dtype="int16", device=device) as stream:
        if on_stream is not None:
            on_stream(stream)
        try:
            for pos in range(0, len(samples), chunk_frames):
                if abort_event is not None and abort_event.is_set():
                    abort_fn = getattr(stream, "abort", None)
                    if callable(abort_fn):
                        abort_fn()
                    break
                stream.write(samples[pos : pos + chunk_frames])
        finally:
            if on_stream is not None:
                on_stream(None)


def play_wav_bytes(
    wav: bytes,
    *,
    output_device: str = "",
    abort_event: threading.Event | None = None,
    sd_mod: Any = None,
    block_ms: int = 35,
    on_device_error: Callable[[str], None] | None = None,
    on_stream: Callable[[Any], None] | None = None,
) -> None:
    """Play WAV audio through the selected speaker device with sub-40ms cancellation."""
    if abort_event is not None and abort_event.is_set():
        return
    decoded = _decode_pcm_wav(wav)
    if decoded is None:
        host.play_wav(wav, abort_event=abort_event)
        return
    samples, rate, channels = decoded
    try:
        sd = sd_mod
        if sd is None:
            import sounddevice as sd
    except (ImportError, OSError, RuntimeError):
        host.play_wav(wav, abort_event=abort_event)
        return

    dev_idx = resolve_device_index(output_device, "output", sd_mod=sd)
    try:
        _stream_chunks(sd, samples, rate, channels, dev_idx, block_ms, abort_event, on_stream)
    except Exception as exc:  # noqa: BLE001 - PortAudio raises dynamically typed backend errors
        if is_device_disconnect_error(exc):
            if on_device_error is not None:
                on_device_error(str(exc))
            if dev_idx is not None and not (abort_event and abort_event.is_set()):
                try:
                    _stream_chunks(sd, samples, rate, channels, None, block_ms, abort_event, on_stream)
                    return
                except (OSError, RuntimeError, ValueError):
                    pass
        if not (abort_event and abort_event.is_set()):
            host.play_wav(wav, abort_event=abort_event)


class InterruptiblePlayer:
    """Serialized, generation-tokenized TTS player supporting instant barge-in and rate control."""

    def __init__(
        self,
        *,
        speak_fn: Callable[..., None] | None = None,
        settings_getter: Callable[[], dict[str, Any]] | None = None,
        on_start: Callable[[int], None] | None = None,
        on_idle: Callable[[int], None] | None = None,
        on_device_error: Callable[[str], None] | None = None,
    ) -> None:
        self._speak_fn = speak_fn or self._default_speak
        self._settings_getter = settings_getter or dict
        self._on_start = on_start
        self._on_idle = on_idle
        self._on_device_error = on_device_error

        self._lock = threading.Lock()
        self._generation = 1
        self._playing = False
        self._closed = False
        self._aborts: dict[int, threading.Event] = {}
        self._active_stream: Any = None
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._queue: queue.Queue[tuple[int, str, VoiceConfig] | None] = queue.Queue()
        self._worker = threading.Thread(target=self._loop, name="jarvis-tts-player", daemon=True)
        self._worker.start()

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    def _abort_event_for(self, gen: int) -> threading.Event:
        with self._lock:
            ev = self._aborts.get(gen)
            if ev is None:
                ev = threading.Event()
                self._aborts[gen] = ev
            return ev

    def enqueue(self, text: str, config: VoiceConfig, *, generation: int | None = None) -> int:
        chunks = speech.split_sentences(text)
        if not chunks:
            return self.generation
        with self._lock:
            if self._closed:
                return self._generation
            gen = self._generation if generation is None else generation
            if gen != self._generation:
                return self._generation
            self._aborts.setdefault(gen, threading.Event())
            self._idle_event.clear()
            for chunk in chunks:
                self._queue.put((gen, chunk, config))
            return gen

    def stop(self) -> int:
        """Immediately halt in-flight speech and clear pending chunks."""
        with self._lock:
            old_gen = self._generation
            self._generation += 1
            new_gen = self._generation
            old_ev = self._aborts.get(old_gen)
            if old_ev is not None:
                old_ev.set()
            for g, ev in list(self._aborts.items()):
                if g < new_gen:
                    ev.set()
            stream = self._active_stream
            self._active_stream = None
            was_playing = self._playing
            self._playing = False
            self._drain_queue_locked()
            self._idle_event.set()
        if stream is not None:
            try:
                stream.abort()
            except (OSError, RuntimeError):
                pass
        ack.stop()
        if was_playing and self._on_idle is not None:
            self._notify(self._on_idle, new_gen)
        return new_gen

    def wait_idle(self, timeout: float = 5.0) -> bool:
        return self._idle_event.wait(timeout=timeout)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self.stop()
        self._queue.put(None)
        if self._worker.is_alive() and self._worker is not threading.current_thread():
            self._worker.join(timeout=2.0)

    def _drain_queue_locked(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                self._queue.put(None)
                break
            self._queue.task_done()

    def _set_active_stream(self, stream: Any) -> None:
        with self._lock:
            self._active_stream = stream

    def _default_speak(self, text: str, config: VoiceConfig, abort_event: threading.Event, *, generation: int) -> None:
        _ = generation
        engine = config.tts_engine or "system"
        if engine != "system":
            settings = dict(self._settings_getter() or {})
            try:
                wav = speech.synthesize(
                    text[:900],
                    engine,
                    settings,
                    config.tts_cloud_model,
                    config.tts_cloud_voice,
                    rate=config.tts_rate,
                )
                play_wav_bytes(
                    wav,
                    output_device=config.output_device,
                    abort_event=abort_event,
                    on_device_error=self._on_device_error,
                    on_stream=self._set_active_stream,
                )
                return
            except Exception as exc:  # noqa: BLE001 - never silence user when cloud/local TTS fails
                log.warning("backend TTS %s failed, falling back to system voice: %s", engine, exc)
        if not abort_event.is_set():
            ack.speak_sync(text[:600], config.tts_voice, rate=config.tts_rate, abort_event=abort_event)

    def _notify(self, fn: Callable[[int], None] | None, gen: int) -> None:
        if fn is None:
            return
        try:
            fn(gen)
        except Exception:
            log.debug("player callback failed", exc_info=True)

    def _loop(self) -> None:
        active_gen: int | None = None
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            gen, text, cfg = item
            try:
                with self._lock:
                    current_gen = self._generation
                    abort_ev = self._aborts.get(gen)
                    closed = self._closed
                if closed or gen != current_gen or (abort_ev is not None and abort_ev.is_set()):
                    continue

                if active_gen != gen:
                    active_gen = gen
                    with self._lock:
                        self._playing = True
                    self._notify(self._on_start, gen)

                if abort_ev is None:
                    abort_ev = self._abort_event_for(gen)
                self._speak_fn(text, cfg, abort_ev, generation=gen)
            except Exception:
                log.exception("TTS playback chunk failed")
            finally:
                self._queue.task_done()
                finished_gen: int | None = None
                with self._lock:
                    # Prune finished/aborted events while keeping the current generation.
                    for old in [g for g in self._aborts if g < self._generation]:
                        self._aborts.pop(old, None)
                    should_set_idle = False
                    if self._queue.empty() and self._playing and gen == self._generation:
                        self._playing = False
                        finished_gen = gen
                        active_gen = None
                        should_set_idle = True
                    elif self._queue.empty() and not self._playing:
                        should_set_idle = True
                if finished_gen is not None:
                    self._notify(self._on_idle, finished_gen)
                if should_set_idle:
                    self._idle_event.set()
