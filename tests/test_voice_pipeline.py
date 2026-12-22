"""TDD tests for the modular voice subsystem (devices, VAD, player, session, wake PTT)."""

from __future__ import annotations

import asyncio
import threading
import time
import wave
from io import BytesIO
from types import SimpleNamespace
from typing import Any

import numpy as np

from jarvis import speech, wake
from jarvis.voice import (
    BargeInDetector,
    EnergyVAD,
    InterruptiblePlayer,
    SileroOnnxVAD,
    VoiceConfig,
    VoiceSessionManager,
    classify_voice_control,
    is_device_disconnect_error,
    list_audio_devices,
    play_wav_bytes,
    resolve_device_index,
)


def _tone_wav_bytes(ms: int = 120, rate: int = 16000) -> bytes:
    n = int(rate * ms / 1000)
    pcm = (np.sin(np.linspace(0, 20.0, n)) * 12000).astype("<i2").tobytes()
    buf = BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


class _FakeSD:
    def __init__(self) -> None:
        self.opened: list[dict[str, Any]] = []
        self.writes: list[bytes] = []
        self.aborted = False
        self.fail_devices: set[int] = set()
        self.devices = [
            {"name": "Built-in Mic", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 48000.0},
            {"name": "USB Headset Mic", "hostapi": 0, "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 16000.0},
            {"name": "Built-in Speakers", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
            {"name": "Studio Headphones", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
        ]
        self.hostapis = [{"name": "Windows WASAPI", "default_input_device": 0, "default_output_device": 2}]
        self.default = SimpleNamespace(device=(0, 2))

    def query_devices(self, device=None, kind=None):
        if device is None and kind is None:
            return list(self.devices)
        if kind == "input" and device is None:
            return self.devices[0]
        if kind == "output" and device is None:
            return self.devices[2]
        return self.devices[int(device)]

    def query_hostapis(self, index=None):
        return self.hostapis[index] if index is not None else list(self.hostapis)

    def OutputStream(self, **kwargs):
        sd_ref = self
        dev = kwargs.get("device")
        if dev in self.fail_devices:
            raise RuntimeError("PortAudioError: Invalid output device")

        class _Stream:
            def __enter__(self_inner):
                sd_ref.opened.append(dict(kwargs))
                return self_inner

            def __exit__(self_inner, *exc):
                return False

            def write(self_inner, chunk):
                sd_ref.writes.append(bytes(chunk))
                time.sleep(0.01)

            def abort(self_inner):
                sd_ref.aborted = True

        return _Stream()


# -- Devices ------------------------------------------------------------------------------------


def test_audio_device_discovery_and_resolution():
    sd = _FakeSD()
    listed = list_audio_devices(sd_mod=sd)
    assert [d["name"] for d in listed["inputs"]] == ["Built-in Mic", "USB Headset Mic"]
    assert [d["name"] for d in listed["outputs"]] == ["Built-in Speakers", "Studio Headphones"]
    assert listed["inputs"][0]["is_default"] is True
    assert listed["outputs"][0]["is_default"] is True

    assert resolve_device_index("", "input", sd_mod=sd) is None
    assert resolve_device_index("default", "input", sd_mod=sd) is None
    assert resolve_device_index("USB Headset Mic", "input", sd_mod=sd) == 1
    assert resolve_device_index("headset", "input", sd_mod=sd) == 1
    assert resolve_device_index("3", "output", sd_mod=sd) == 3
    assert resolve_device_index("99", "output", sd_mod=sd) is None
    assert resolve_device_index("Missing Mic", "input", sd_mod=sd) is None
    assert list_audio_devices(sd_mod=SimpleNamespace(query_devices=lambda: (_ for _ in ()).throw(OSError("no audio")))) == {"inputs": [], "outputs": []}


def test_device_disconnect_error_detection():
    assert is_device_disconnect_error(RuntimeError("Error opening InputStream: Invalid device"))
    assert is_device_disconnect_error(RuntimeError("PortAudioError: Unanticipated host error"))
    assert is_device_disconnect_error(RuntimeError("No microphone was found."))
    assert not is_device_disconnect_error(ValueError("bad argument count"))


# -- VAD & Barge-in -----------------------------------------------------------------------------


def test_energy_vad_and_silero_fallback():
    vad = EnergyVAD(start_frames=2, end_frames=2, min_rms=100.0)
    quiet = np.zeros(1280, dtype=np.int16)
    loud = np.full(1280, 1200, dtype=np.int16)

    assert not vad.is_speech(quiet)
    assert vad.process(loud).started is False
    res = vad.process(loud)
    assert res.started is True and res.is_speech is True
    assert vad.process(quiet).ended is False
    res_end = vad.process(quiet)
    assert res_end.ended is True and res_end.is_speech is False

    silero = SileroOnnxVAD(session=None)
    assert silero.is_speech(loud) in (True, False)
    silero.reset()

    silero_live = SileroOnnxVAD(session=lambda _pcm, _sr: 0.92, threshold=0.5)
    assert silero_live.is_speech(loud) is True

    def broken_silero(_pcm, _sr):
        raise RuntimeError("onnx failed")

    silero_fallback = SileroOnnxVAD(session=broken_silero)
    assert silero_fallback.is_speech(quiet) is False


def test_barge_in_detector_requires_sustained_speech():
    triggered: list[float] = []
    det = BargeInDetector(on_barge_in=lambda rms: triggered.append(rms), min_frames=3, min_rms=350.0)
    spike = np.full(1280, 900, dtype=np.int16)
    quiet = np.zeros(1280, dtype=np.int16)

    # Single transient click does not trigger barge-in.
    det.feed(spike)
    det.feed(quiet)
    assert triggered == []

    # Three consecutive loud frames trigger once.
    det.feed(spike)
    det.feed(spike)
    det.feed(spike)
    assert len(triggered) == 1
    det.feed(spike)
    assert len(triggered) == 1  # debounced until reset


# -- Speech chunking & InterruptiblePlayer ------------------------------------------------------


def test_split_sentences_keeps_prosody_and_handles_markdown():
    text = "Hello! Here is the plan:\n```python\nprint('hi')\n```\nFirst step done. Second check passed."
    chunks = speech.split_sentences(text)
    assert len(chunks) >= 2
    assert "```" not in " ".join(chunks)
    assert any("First step done" in c for c in chunks)


def test_play_wav_bytes_selects_output_device_and_recovers_on_disconnect(monkeypatch):
    from jarvis import ack, host

    sd = _FakeSD()
    wav = _tone_wav_bytes(100)
    play_wav_bytes(wav, output_device="Studio Headphones", sd_mod=sd, block_ms=25)
    assert sd.opened and sd.opened[0]["device"] == 3

    # Non-PCM bytes fall back to host.play_wav cleanly.
    host_calls: list[bytes] = []
    monkeypatch.setattr(host, "play_wav", lambda data, abort_event=None: host_calls.append(data))
    play_wav_bytes(b"not-a-wav", sd_mod=sd)
    assert host_calls == [b"not-a-wav"]

    # Abort event halts PCM playback cleanly mid-stream.
    abort_mid = threading.Event()
    streams_seen: list[Any] = []
    long_wav = _tone_wav_bytes(300)

    def _capture_stream(s: Any) -> None:
        if s is not None:
            streams_seen.append(s)
            abort_mid.set()

    play_wav_bytes(long_wav, sd_mod=sd, block_ms=20, on_stream=_capture_stream, abort_event=abort_mid)
    assert streams_seen and sd.aborted is True

    # Default speak succeeds via synthesized WAV when cloud/edge TTS succeeds, and falls back on error.
    synth_wav = _tone_wav_bytes(40)
    played_via_sd: list[bytes] = []
    monkeypatch.setattr(speech, "synthesize", lambda *a, **kw: synth_wav)
    monkeypatch.setattr(host, "play_wav", lambda data, abort_event=None: played_via_sd.append(data))
    p_synth = InterruptiblePlayer(settings_getter=dict)
    try:
        # Patch play_wav_bytes inside player module indirectly via speech.synthesize + host fallback when sd fails
        from jarvis.voice import player as player_mod
        monkeypatch.setattr(player_mod, "play_wav_bytes", lambda w, **kw: played_via_sd.append(w))
        p_synth.enqueue("Synthesized cloud response ready.", VoiceConfig(tts_engine="edge", tts_rate=1.2))
        assert p_synth.wait_idle(timeout=2.0)
        assert played_via_sd == [synth_wav]
    finally:
        p_synth.close()

    # Default speak falls back from failed cloud engine to system voice.
    ack_calls: list[tuple[str, float]] = []
    monkeypatch.setattr(speech, "synthesize", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(ack, "speak_sync", lambda txt, _v="", rate=1.0, abort_event=None: ack_calls.append((txt, rate)))
    default_player = InterruptiblePlayer(settings_getter=dict)
    try:
        default_player.enqueue("Testing fallback speech engine.", VoiceConfig(tts_engine="edge", tts_rate=1.15))
        assert default_player.wait_idle(timeout=2.0)
        assert ack_calls == [("Testing fallback speech engine.", 1.15)]
    finally:
        default_player.close()

    # Disconnect on explicit output device falls back to default output and notifies callback.
    sd2 = _FakeSD()
    sd2.fail_devices.add(3)
    errors: list[str] = []
    play_wav_bytes(
        wav,
        output_device="Studio Headphones",
        sd_mod=sd2,
        block_ms=25,
        on_device_error=lambda msg: errors.append(msg),
    )
    assert errors and sd2.opened[-1]["device"] is None


def test_interruptible_player_concurrent_interruption_and_rate():
    played: list[tuple[int, str, float]] = []
    states: list[str] = []
    started = threading.Event()
    release_first = threading.Event()

    def fake_speak(text: str, cfg: VoiceConfig, abort: threading.Event, *, generation: int) -> None:
        if "First sentence" in text:
            started.set()
            # Simulate real playback polling abort_event.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not release_first.is_set():
                if abort.is_set():
                    return
                time.sleep(0.01)
        if not abort.is_set():
            played.append((generation, text, cfg.tts_rate))

    player = InterruptiblePlayer(
        speak_fn=fake_speak,
        on_start=lambda gen: states.append(f"start:{gen}"),
        on_idle=lambda gen: states.append(f"idle:{gen}"),
    )
    try:
        cfg = VoiceConfig(tts_rate=1.35)
        gen1 = player.enqueue("First sentence that is long enough. Second sentence should be skipped.", cfg)
        assert started.wait(timeout=1.5)

        # Interrupt mid-first-sentence and enqueue new reply (generation bump).
        player.stop()
        assert player.generation > gen1

        gen2 = player.enqueue("Replacement response at faster speed.", cfg)
        release_first.set()
        assert player.wait_idle(timeout=2.0)

        assert all(g == gen2 for g, _txt, _r in played)
        assert any("Replacement response" in t and r == 1.35 for _g, t, r in played)
        assert not any("Second sentence" in t for _g, t, _r in played)
        assert states[-1] == f"idle:{gen2}"
    finally:
        release_first.set()
        player.close()


# -- VoiceSessionManager & State Machine --------------------------------------------------------


def test_voice_control_phrase_classification():
    assert classify_voice_control("stop speaking") == "stop_speaking"
    assert classify_voice_control("Jarvis, be quiet!") == "stop_speaking"
    assert classify_voice_control("cancel that task") == "cancel_task"
    assert classify_voice_control("abort") == "cancel_task"
    assert classify_voice_control("stop") == "stop"
    assert classify_voice_control("open chrome") == "none"


async def test_session_manager_states_ptt_streaming_barge_in_and_cancellation():
    events: list[dict[str, Any]] = []
    submitted: list[str] = []
    cancelled_runs: list[str] = []
    spoken: list[tuple[str, float]] = []
    ptt_calls: list[str] = []
    chunk_started = threading.Event()
    allow_chunk_finish = threading.Event()

    def slow_synth_play(text: str, cfg: VoiceConfig, abort: threading.Event, *, generation: int) -> None:
        chunk_started.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not allow_chunk_finish.is_set():
            if abort.is_set():
                return
            time.sleep(0.01)
        if not abort.is_set():
            spoken.append((text, cfg.tts_rate))

    class _FakeWakeBackend:
        def __init__(self):
            self.device_selector = ""
            self.configs: list[VoiceConfig] = []

        def apply_config(self, cfg: VoiceConfig) -> None:
            self.configs.append(cfg)
            self.device_selector = cfg.input_device

        def start_ptt(self) -> bool:
            ptt_calls.append("start")
            return True

        def stop_ptt(self) -> bool:
            ptt_calls.append("stop")
            return True

        def cancel_listen(self) -> None:
            ptt_calls.append("cancel")

        def stop(self) -> None:
            ptt_calls.append("shutdown")

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_submit(text: str, meta: dict[str, Any]) -> str:
        submitted.append(text)
        return f"run-{len(submitted)}"

    async def on_cancel_run() -> bool:
        cancelled_runs.append("cancelled")
        return True

    loop = asyncio.get_running_loop()
    player = InterruptiblePlayer(speak_fn=slow_synth_play)
    mgr = VoiceSessionManager(
        config=VoiceConfig(tts_rate=1.2, input_device="USB Mic", output_device="Headphones", barge_in=True),
        loop=loop,
        player=player,
        wake_backend=_FakeWakeBackend(),
        on_event=on_event,
        on_submit=on_submit,
        on_cancel_task=on_cancel_run,
    )
    try:
        mgr.attach_player_callbacks()
        assert mgr.state == "idle"

        # 1. PTT start while idle -> listening -> empty cancel -> idle
        await mgr.start_ptt()
        assert mgr.state == "listening"
        assert ptt_calls[-1] == "start"
        await mgr.stop_ptt()
        assert ptt_calls[-1] == "stop"

        # 2. Wake + streaming response playback -> state becomes speaking
        await mgr.handle_wake_event(0.95, "", "early")
        assert mgr.state == "wake"
        await mgr.handle_wake_event(1.0, "Tell me about Mars.", "final")
        assert mgr.state == "processing"
        assert submitted[-1] == "Tell me about Mars."

        mgr.begin_response("run-1", voice_turn=True)
        mgr.on_text_delta("run-1", "Mars is the fourth planet from the Sun. ")
        assert chunk_started.wait(timeout=1.5)
        await asyncio.sleep(0.05)
        assert mgr.state == "speaking"

        # 3. Voice barge-in stops speech immediately without triggering LLM
        loud = np.full(1280, 1400, dtype=np.int16)
        for _ in range(3):
            mgr.on_mic_frame(loud)
        await asyncio.sleep(0.05)
        assert mgr.state != "speaking"

        # 4. Restart speech, verify stop-speaking voice command only stops speech
        chunk_started.clear()
        mgr.begin_response("run-2", voice_turn=True)
        mgr.on_text_delta("run-2", "This is another full spoken sentence for cancellation testing.")
        assert chunk_started.wait(timeout=1.5)
        await asyncio.sleep(0.05)
        await mgr.handle_wake_event(1.0, "stop speaking", "final")
        assert len(cancelled_runs) == 0  # task itself was NOT cancelled
        assert len(submitted) == 1       # did NOT submit "stop speaking" to LLM

        # 5. Voice-triggered cancellation cancels active task AND stops speech
        mgr.set_active_run("run-3")
        await mgr.handle_wake_event(1.0, "cancel task", "final")
        assert cancelled_runs == ["cancelled"]
        assert mgr.state == "idle"
        assert len(submitted) == 1

        # 6. Browser fallback mode suppresses backend synthesis
        mgr.update_config(VoiceConfig(browser_tts_fallback=True, speak_replies=True))
        spoken.clear()
        allow_chunk_finish.set()
        mgr.begin_response("run-4", voice_turn=True)
        mgr.on_text_delta("run-4", "Should be spoken by browser fallback only.")
        mgr.finish_response("run-4", "Should be spoken by browser fallback only.")
        await asyncio.sleep(0.05)
        assert spoken == []

        # 7. Partial wake transcript, "ended", bare "stop", barge-in disabled, and response cancel paths
        mgr.update_config(VoiceConfig(browser_tts_fallback=False, speak_replies=True, barge_in=False))
        await mgr.handle_wake_event(0.5, "turn on", "partial")
        assert mgr.state == "listening"
        await mgr.handle_wake_event(0.0, "", "ended")
        assert mgr.state == "idle"
        await mgr.handle_wake_event(1.0, "", "final")
        assert mgr.state == "idle"

        # Bare "stop" with active run cancels task; without active run stops speaking.
        mgr.set_active_run("run-5")
        await mgr.handle_wake_event(1.0, "stop", "final")
        assert len(cancelled_runs) == 2

        mgr.set_active_run(None)
        mgr.begin_response("run-6", voice_turn=True)
        mgr.on_text_delta("run-6", "Short.")
        mgr.on_text_delta("run-6", " Complete first clause.")
        mgr.finish_response("run-6", "", cancelled=True)
        assert mgr.on_mic_frame(loud) is False  # barge_in disabled

        seen_states = [e.get("state") for e in events if e.get("type") == "voice.session"]
        assert {"wake", "listening", "processing", "speaking"}.issubset(set(seen_states))
    finally:
        allow_chunk_finish.set()
        await mgr.close()


async def test_audio_device_disconnect_and_bounded_recovery():
    events: list[dict[str, Any]] = []
    attempts = 0

    async def fake_reconnect() -> bool:
        nonlocal attempts
        attempts += 1
        return attempts >= 2

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    loop = asyncio.get_running_loop()
    mgr = VoiceSessionManager(
        config=VoiceConfig(wake_enabled=True),
        loop=loop,
        player=InterruptiblePlayer(speak_fn=lambda *a, **kw: None),
        on_event=on_event,
        reconnect_fn=fake_reconnect,
        recovery_delays=(0.02, 0.02, 0.02),
    )
    try:
        await mgr.report_device_error("input", "Audio device disconnected", recoverable=True)
        assert mgr.state == "error"
        for _ in range(30):
            if mgr.state != "error":
                break
            await asyncio.sleep(0.02)
        assert attempts == 2
        assert mgr.state == "idle"
        assert any(e.get("type") == "voice.session" and e.get("state") == "error" for e in events)

        # Permanent failure stops cleanly after max retries without infinite loop.
        attempts_perm = 0

        async def always_fail() -> bool:
            nonlocal attempts_perm
            attempts_perm += 1
            return False

        mgr.reconnect_fn = always_fail
        await mgr.report_device_error("input", "USB microphone unplugged", recoverable=True)
        await asyncio.sleep(0.15)
        assert attempts_perm == 3
        assert mgr.state == "error"
    finally:
        await mgr.close()


def test_wake_listener_ptt_and_device_hooks(monkeypatch):
    seen: list[tuple[float, str, str]] = []
    w = wake.WakeListener(lambda s, t, stage: seen.append((s, t, stage)))
    w.state = "listening"
    w.listen_window = 5.0

    assert w.start_ptt() is True
    assert w.capturing is True
    assert seen[-1][2] == "early"

    w._fire_final(1.0, "", False, "check my calendar")
    assert seen[-1] == (1.0, "check my calendar", "partial")

    # Releasing PTT closes capture synchronously or via queue
    w.stop_ptt()
    assert w.capturing is False
    assert seen[-1] == (1.0, "check my calendar", "final")


# -- Gateway, Settings, Protocol & Android Parity -----------------------------------------------


def test_settings_validation_and_android_protocol_parity():
    from pathlib import Path

    from jarvis import gateway, protocol

    patched = gateway.validate_settings_patch({
        "voice": {
            "tts_rate": 1.4,
            "input_device": "USB Headset Mic",
            "output_device": "Studio Headphones",
            "barge_in": True,
            "browser_tts_fallback": False,
        }
    })
    assert patched["voice"]["tts_rate"] == 1.4
    assert patched["voice"]["input_device"] == "USB Headset Mic"

    for bad in ({"tts_rate": 4.0}, {"barge_in": "yes"}, {"input_device": "bad\x00name"}):
        try:
            gateway.validate_settings_patch({"voice": bad})
            raise AssertionError(f"expected rejection for {bad}")
        except ValueError:
            pass

    parsed_ptt = protocol.client_adapter.validate_python({"type": "voice.ptt", "action": "start"})
    assert parsed_ptt.action == "start"
    parsed_stop = protocol.client_adapter.validate_python({"type": "voice.stop_speaking"})
    assert parsed_stop.type == "voice.stop_speaking"

    kt = (Path(__file__).resolve().parents[1]
          / "android/app/src/main/java/com/jarvis/app/JarvisClient.kt").read_text(encoding="utf-8")
    for required in ('"voice.session"', '"voice.ptt"', '"voice.stop_speaking"'):
        assert required in kt


async def test_hub_voice_integration_ptt_barge_in_and_streaming(tmp_path, monkeypatch):
    from jarvis import gateway, protocol
    from jarvis.store import Store

    # Prevent tests from opening real hardware microphone streams or loading Whisper weights.
    wake_applies: list[bool] = []
    monkeypatch.setattr(
        wake.WakeListener,
        "apply",
        lambda self, enabled, *a, **kw: wake_applies.append(bool(enabled)),
    )

    spoken_chunks: list[str] = []
    store = Store(tmp_path / "jarvis.db")
    hub = gateway.Hub("test-token", store=store)
    hub.loop = asyncio.get_running_loop()
    hub.voice.loop = hub.loop
    hub.voice.player._speak_fn = lambda txt, _cfg, abort, *, generation: (
        spoken_chunks.append(txt) if not abort.is_set() else None
    )
    broadcasts: list[dict[str, Any]] = []

    async def fake_broadcast(m: dict[str, Any]) -> None:
        hub._track_reply(m)
        broadcasts.append(m)

    hub.broadcast = fake_broadcast  # type: ignore[method-assign]
    hub.voice.on_event = fake_broadcast

    submitted: list[str] = []

    async def fake_submit(text: str):
        submitted.append(text)
        return SimpleNamespace(id="r-voice")

    hub.orchestrator.submit = fake_submit  # type: ignore[method-assign]

    class _DummyWS:
        async def send_text(self, _raw: str) -> None:
            pass

    try:
        ws = _DummyWS()
        await hub.handle(ws, protocol.VoicePtt(type="voice.ptt", action="start"))
        assert wake_applies == [True]
        assert hub.voice.state == "listening"
        assert hub.wake.capturing is True

        await hub.handle(ws, protocol.VoicePtt(type="voice.ptt", action="stop"))
        await asyncio.sleep(0.05)

        assert await hub.voice.toggle_ptt() is True
        assert await hub.voice.toggle_ptt() is False
        assert hub.voice.status()["tts_rate"] == 1.0
        assert "inputs" in hub.voice.list_devices()

        # Simulate assistant turn when backend TTS owns speech
        hub.voice.update_config(VoiceConfig(speak_replies=True, browser_tts_fallback=False, tts_rate=1.25))
        await hub.broadcast({"type": "assistant.start", "run_id": "r1"})
        await hub.broadcast({"type": "assistant.delta", "run_id": "r1", "text": "Systems online and calibrated. "})
        await hub.broadcast({"type": "assistant.done", "run_id": "r1", "cancelled": False, "has_tools": False})
        assert hub.voice.player.wait_idle(timeout=2.0)
        assert any("Systems online and calibrated" in chunk for chunk in spoken_chunks)

        # Sending VoiceStopSpeaking or UserMessage interrupts cleanly
        await hub.handle(ws, protocol.VoiceStopSpeaking(type="voice.stop_speaking"))
        await hub.handle(ws, protocol.UserMessage(type="user.message", text="hello jarvis"))
        assert submitted[-1] == "hello jarvis"

        integ = await hub.integrations()
        assert "audio_devices" in integ and "voice_session" in integ
    finally:
        await hub.voice.close()
        hub.clipboard.stop()
        hub.timers.close()
        hub.scheduler.close()
        hub.bg_engine.close()
        await hub.mcp.aclose()
        await hub.router.aclose()
        store.close()

