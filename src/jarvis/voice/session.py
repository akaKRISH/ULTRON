"""VoiceSessionManager: coordinates wake word, PTT, barge-in, streaming TTS, cancellation, and recovery."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any

from .devices import list_audio_devices
from .interfaces import DeviceKind, VoiceConfig, VoiceControlAction, VoiceState, WakeWordProtocol
from .player import InterruptiblePlayer
from .vad import BargeInDetector

log = logging.getLogger(__name__)

_SENTENCE_RE = re.compile(r"^(.*?[.!?])(?:\s+|$)(.*)$", re.DOTALL)
_STOP_SPEAKING_PHRASES = frozenset({
    "stop speaking",
    "stop talking",
    "be quiet",
    "quiet",
    "silence",
    "shut up",
    "mute yourself",
})
_CANCEL_TASK_PHRASES = frozenset({
    "cancel",
    "cancel that",
    "cancel task",
    "cancel that task",
    "cancel this task",
    "cancel current task",
    "abort",
    "abort task",
    "abort that",
    "stop task",
    "stop current task",
    "stop everything",
    "never mind",
    "nevermind",
})


def classify_voice_control(text: str) -> VoiceControlAction:
    """Classify immediate voice control utterances before sending to the orchestrator."""
    words = [m.group(0).lower() for m in re.finditer(r"[A-Za-z]+", text)]
    if not words:
        return "none"
    # Strip trailing or leading wake name/greeting if someone says "Jarvis stop speaking please".
    greetings = {"hey", "hi", "ok", "okay", "jarvis", "please"}
    while words and words[0] in greetings:
        words.pop(0)
    while words and words[-1] in {"jarvis", "please", "now"}:
        words.pop()
    norm = " ".join(words)
    if not norm:
        return "none"
    if norm in _STOP_SPEAKING_PHRASES:
        return "stop_speaking"
    if norm in _CANCEL_TASK_PHRASES:
        return "cancel_task"
    if norm == "stop":
        return "stop"
    return "none"


class VoiceSessionManager:
    """Owns the full-duplex voice interaction lifecycle cleanly without coupling to HTTP/UI."""

    def __init__(
        self,
        *,
        config: VoiceConfig | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        player: InterruptiblePlayer | None = None,
        wake_backend: WakeWordProtocol | None = None,
        on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_submit: Callable[[str, dict[str, Any]], Awaitable[str]] | None = None,
        on_cancel_task: Callable[[], Awaitable[bool]] | None = None,
        reconnect_fn: Callable[[], Awaitable[bool]] | None = None,
        barge_in_detector: BargeInDetector | None = None,
        recovery_delays: tuple[float, ...] = (1.5, 3.0, 6.0, 12.0, 20.0),
    ) -> None:
        self.config = config or VoiceConfig()
        self.loop = loop
        self.player = player or InterruptiblePlayer()
        self.wake_backend = wake_backend
        self.on_event = on_event
        self.on_submit = on_submit
        self.on_cancel_task = on_cancel_task
        self.reconnect_fn = reconnect_fn
        self.recovery_delays = recovery_delays

        self.state: VoiceState = "idle"
        self.last_error: str = ""
        self.last_transcript: str = ""
        self.ptt_active: bool = False
        self._active_run_id: str | None = None
        self._voice_runs: set[str] = set()
        self._stream_buffers: dict[str, str] = {}
        self._stream_gens: dict[str, int] = {}
        self._recovery_task: asyncio.Task[None] | None = None
        self._closed = False
        self._barge_in = barge_in_detector or BargeInDetector(on_barge_in=self._on_barge_in_sync)

    def attach_player_callbacks(self) -> None:
        """Bind InterruptiblePlayer start/idle hooks to session state transitions."""
        self.player._on_start = self._on_player_start_sync
        self.player._on_idle = self._on_player_idle_sync
        self.player._on_device_error = self._on_player_device_error_sync

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "error": self.last_error,
            "ptt_active": self.ptt_active,
            "input_device": self.config.input_device,
            "output_device": self.config.output_device,
            "tts_rate": self.config.tts_rate,
            "barge_in": self.config.barge_in,
            "browser_tts_fallback": self.config.browser_tts_fallback,
            "speaking": self.player.is_playing,
            "active_run_id": self._active_run_id,
        }

    def list_devices(self) -> dict[str, list[dict[str, Any]]]:
        return list_audio_devices()

    def update_config(self, config: VoiceConfig) -> None:
        self.config = config
        if self.wake_backend is not None:
            self.wake_backend.apply_config(config)

    def set_active_run(self, run_id: str | None) -> None:
        self._active_run_id = run_id
        if run_id is None and self.state == "processing" and not self.player.is_playing:
            self._schedule_coro(self._set_state("idle"))

    # -- Streaming TTS pipeline -----------------------------------------------------------------

    def begin_response(self, run_id: str, *, voice_turn: bool = False) -> None:
        if voice_turn:
            self._voice_runs.add(run_id)
        if not self._should_speak_on_backend(run_id):
            return
        self._stream_buffers[run_id] = ""
        self._stream_gens[run_id] = self.player.generation

    def on_text_delta(self, run_id: str, delta: str) -> None:
        if run_id not in self._stream_buffers or not delta:
            return
        if not self._should_speak_on_backend(run_id):
            return
        buf = self._stream_buffers[run_id] + delta
        gen = self._stream_gens.get(run_id)
        while True:
            match = _SENTENCE_RE.match(buf.lstrip())
            if not match:
                break
            sentence, rest = match.group(1).strip(), match.group(2)
            # Wait for another clause if sentence fragment is too short unless followed by newline/more text.
            if len(sentence) < 18 and not rest:
                break
            self.player.enqueue(sentence, self.config, generation=gen)
            buf = rest
        self._stream_buffers[run_id] = buf

    def finish_response(self, run_id: str, full_text: str = "", *, cancelled: bool = False) -> None:
        had_buffer = run_id in self._stream_buffers
        tail = self._stream_buffers.pop(run_id, "")
        gen = self._stream_gens.pop(run_id, None)
        should_speak = self._should_speak_on_backend(run_id)
        self._voice_runs.discard(run_id)
        if self._active_run_id == run_id:
            self._active_run_id = None

        if cancelled:
            self.player.stop()
            self._schedule_coro(self._set_state("idle"))
            return
        if not should_speak:
            if self.state == "processing" and not self.player.is_playing:
                self._schedule_coro(self._set_state("idle"))
            return
        if had_buffer:
            if tail.strip():
                self.player.enqueue(tail.strip(), self.config, generation=gen)
        elif full_text.strip():
            self.player.enqueue(full_text.strip(), self.config)
        if not self.player.is_playing and self.state == "processing":
            self._schedule_coro(self._set_state("idle"))

    def _should_speak_on_backend(self, run_id: str) -> bool:
        if self.config.browser_tts_fallback:
            return False
        return self.config.speak_replies or (run_id in self._voice_runs)

    # -- Push-to-talk & Wake --------------------------------------------------------------------

    async def start_ptt(self) -> None:
        await self.stop_speaking(reason="ptt")
        self.ptt_active = True
        if self.wake_backend is not None:
            self.wake_backend.start_ptt()
        await self._set_state("listening", text="")

    async def stop_ptt(self) -> None:
        self.ptt_active = False
        ended = False
        if self.wake_backend is not None:
            ended = self.wake_backend.stop_ptt()
        if not ended and self.state == "listening":
            await self._set_state("idle", text="")

    async def toggle_ptt(self) -> bool:
        if self.ptt_active or self.state == "listening":
            await self.stop_ptt()
            return False
        await self.start_ptt()
        return True

    async def handle_wake_event(self, score: float, text: str, stage: str) -> None:
        _ = score
        if stage == "early":
            if self.config.barge_in and (self.state == "speaking" or self.player.is_playing):
                await self.stop_speaking(reason="wake_barge_in")
            await self._set_state("wake", text="")
            return

        if stage == "partial":
            self.last_transcript = text
            await self._set_state("listening", text=text)
            return

        if stage == "ended":
            self.ptt_active = False
            await self._emit_session("ended", text="")
            if self.state in ("wake", "listening"):
                await self._set_state("idle", text="")
            return

        if stage == "final":
            self.ptt_active = False
            cleaned = text.strip()
            self.last_transcript = cleaned
            if not cleaned:
                await self._emit_session("final", text="", submitted=True)
                await self._set_state("idle", text="")
                return

            action = classify_voice_control(cleaned)
            if action == "stop_speaking":
                await self.stop_speaking(reason="voice_command")
                await self._emit_session("final", text=cleaned, submitted=True)
                return
            if action == "cancel_task":
                await self.cancel_active_task(reason="voice_command")
                await self._emit_session("final", text=cleaned, submitted=True)
                return
            if action == "stop":
                if self._active_run_id is not None and self.on_cancel_task is not None:
                    await self.cancel_active_task(reason="voice_command")
                else:
                    await self.stop_speaking(reason="voice_command")
                await self._emit_session("final", text=cleaned, submitted=True)
                return

            run_id = ""
            if self.on_submit is not None:
                run_id = await self.on_submit(cleaned, {"source": "voice"})
                if run_id:
                    self._active_run_id = run_id
                    self._voice_runs.add(run_id)
            await self._emit_session("final", text=cleaned, submitted=bool(run_id) or (self.on_submit is not None))
            await self._set_state("processing", text=cleaned)

    # -- Barge-in & Cancellation ----------------------------------------------------------------

    def on_mic_frame(self, pcm_frame: Any, rms: float | None = None) -> bool:
        """Feed a live mic frame for barge-in detection while speaking."""
        if not self.config.barge_in:
            return False
        if self.state != "speaking" and not self.player.is_playing:
            return False
        return self._barge_in.feed(pcm_frame, rms=rms)

    async def stop_speaking(self, *, reason: str = "user") -> None:
        self._stream_buffers.clear()
        self._stream_gens.clear()
        self.player.stop()
        self._barge_in.reset()
        if self.state == "speaking":
            await self._set_state("idle", text="", detail=reason)

    async def cancel_active_task(self, *, reason: str = "user") -> bool:
        await self.stop_speaking(reason=reason)
        if self.wake_backend is not None:
            self.wake_backend.cancel_listen()
        self.ptt_active = False
        cancelled = False
        if self.on_cancel_task is not None:
            cancelled = await self.on_cancel_task()
        self._active_run_id = None
        self._voice_runs.clear()
        await self._set_state("idle", text="", detail=reason)
        return cancelled

    # -- Device disconnection & recovery --------------------------------------------------------

    async def report_device_error(self, kind: DeviceKind, error: str, *, recoverable: bool = True) -> None:
        self.last_error = f"{kind} audio error: {error}".strip()
        self.ptt_active = False
        await self._set_state("error", text="", error=self.last_error)
        if recoverable and self.reconnect_fn is not None and not self._closed:
            if self._recovery_task is None or self._recovery_task.done():
                self._recovery_task = asyncio.create_task(self._recovery_loop())

    async def _recovery_loop(self) -> None:
        for delay in self.recovery_delays:
            if self._closed or self.reconnect_fn is None:
                return
            await asyncio.sleep(delay)
            if self._closed or self.reconnect_fn is None:
                return
            try:
                ok = await self.reconnect_fn()
            except Exception:
                log.debug("voice reconnect attempt failed", exc_info=True)
                ok = False
            if ok:
                self.last_error = ""
                await self._set_state("idle", text="", error="")
                return

    async def close(self) -> None:
        self._closed = True
        if self._recovery_task is not None and not self._recovery_task.done():
            self._recovery_task.cancel()
            try:
                await self._recovery_task
            except asyncio.CancelledError:
                pass
        self.player.close()
        if self.wake_backend is not None:
            self.wake_backend.stop()

    # -- Internal thread-to-loop callbacks ------------------------------------------------------

    def _on_barge_in_sync(self, _rms: float) -> None:
        log.info("barge-in detected: stopping TTS")
        self.player.stop()
        self._barge_in.reset()
        self._schedule_coro(self._set_state("idle", text="", detail="barge_in"))

    def _on_player_start_sync(self, gen: int) -> None:
        if gen == self.player.generation:
            self._barge_in.reset()
            self._schedule_coro(self._set_state("speaking", text=""))

    def _on_player_idle_sync(self, gen: int) -> None:
        if gen == self.player.generation and self.state == "speaking":
            self._barge_in.reset()
            self._schedule_coro(self._set_state("idle", text=""))

    def _on_player_device_error_sync(self, error: str) -> None:
        self._schedule_coro(self.report_device_error("output", error, recoverable=False))

    def _schedule_coro(self, coro: Awaitable[Any]) -> None:
        if self.loop is None or self.loop.is_closed():
            if asyncio.iscoroutine(coro):
                coro.close()
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self.loop:
            asyncio.create_task(coro)
        else:
            asyncio.run_coroutine_threadsafe(coro, self.loop)

    async def _set_state(self, state: VoiceState, *, text: str = "", error: str | None = None, detail: str = "") -> None:
        self.state = state
        await self._emit_session(state, text=text, error=self.last_error if error is None else error, detail=detail)

    async def _emit_session(
        self,
        state: str,
        *,
        text: str = "",
        error: str = "",
        detail: str = "",
        submitted: bool | None = None,
    ) -> None:
        if self.on_event is None:
            return
        payload: dict[str, Any] = {
            "type": "voice.session",
            "state": state,
            "text": text,
            "window_s": self.config.listen_window_s,
            "ptt": self.ptt_active,
            "input_device": self.config.input_device,
            "output_device": self.config.output_device,
        }
        if submitted is not None:
            payload["submitted"] = submitted
        if error:
            payload["error"] = error
        if detail:
            payload["detail"] = detail
        await self.on_event(payload)
