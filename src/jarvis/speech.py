"""Speech engines with universal fallback chains (FR-V8, expanded).

Every STT and TTS engine falls back to the next in the chain if it fails. Free engines (edge-tts,
Groq free tier, Google Cloud free tier, Azure free tier) are preferred over paid ones.

STT fallback chain: chosen engine → Groq (free 2000 req/day) → AssemblyAI → Google Cloud (60 min/mo free)
                    → Azure (5 hr/mo free) → local Whisper (always works).
TTS fallback chain: chosen engine → edge-tts (free, no key, 400+ voices) → Piper (local, neural)
                    → Groq PlayAI → Windows voice (always works).

Keys: model providers reuse their existing keys. Deepgram and ElevenLabs keys are in the vault.
edge-tts needs NO key. Piper needs no key (local ONNX models).
"""

from __future__ import annotations

import io
import logging
import re
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2 as httpx

from . import secrets
from .config import all_specs

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
TIMEOUT_S = 20.0


@dataclass(frozen=True)
class Engine:
    id: str
    label: str
    kind: str  # local | openai | deepgram | elevenlabs | riva | unavailable
    model: str = ""
    voice: str = ""
    note: str = ""


STT_ENGINES: tuple[Engine, ...] = (
    Engine("local", "On this computer (Whisper base)", "local", note="Private. Small model; can mishear accents."),
    Engine("groq", "Groq · Whisper large v3 turbo", "openai", "whisper-large-v3-turbo",
           note="FREE: 2,000 req/day. Fast and accurate."),
    Engine("openai", "OpenAI · GPT-4o mini transcribe", "openai", "gpt-4o-mini-transcribe"),
    Engine("deepgram", "Deepgram · Nova 3", "deepgram", "nova-3",
           note="$200 free credit on signup. Key: deepgram"),
    Engine("elevenlabs", "ElevenLabs · Scribe", "elevenlabs", "scribe_v1",
           note="Key: elevenlabs"),
    Engine("assemblyai", "AssemblyAI · Best", "assemblyai", "best",
           note="Free tier available. Key: assemblyai"),
    Engine("google_cloud", "Google Cloud Speech", "google_cloud", "latest_long",
           note="FREE: 60 min/month. Key: google_cloud"),
    Engine("azure", "Azure Speech", "azure", "",
           note="FREE: 5 hours/month. Key: azure_speech"),
    Engine("nvidia", "NVIDIA · Parakeet TDT 0.6B v2", "riva", "parakeet-tdt-0.6b-v2",
           note="Uses your NVIDIA key. English, with punctuation; about half a second per request."),
)
# NVIDIA hosts speech models behind gRPC (Riva), each addressed by a function id rather than a model name.
# Another hosted NVIDIA speech model can be used by putting its function id in the engine's model field.
NVIDIA_SPEECH_HOST = "grpc.nvcf.nvidia.com:443"
NVIDIA_STT_FUNCTIONS = {"parakeet-tdt-0.6b-v2": "d3fe9151-442b-4204-a70d-5fcc597fd610"}
TTS_ENGINES: tuple[Engine, ...] = (
    Engine("system", "Windows voice (on this computer)", "local", note="Private and instant."),
    Engine("edge_tts", "Microsoft Edge TTS (free, no key)", "edge_tts", "", "en-US-GuyNeural",
           note="FREE: no key needed, 400+ voices, natural quality."),
    Engine("omnivoice", "OmniVoice Neural TTS (local CUDA GPU)", "omnivoice", "k2-fsa/OmniVoice", "male, warm, natural",
           note="Local neural TTS via isolated GPU worker (evicts Ollama if VRAM tight; falls back on low RAM)."),
    Engine("piper", "Piper TTS (local neural voice)", "piper", "en_US-lessac-medium", "",
           note="FREE: local ONNX, fast, natural. No key needed."),
    Engine("openai", "OpenAI · GPT-4o mini TTS", "openai", "gpt-4o-mini-tts", "onyx"),
    Engine("groq", "Groq · PlayAI TTS (free tier)", "openai", "playai-tts", "Fritz-PlayAI",
           note="FREE: same limits as STT."),
    Engine("deepgram", "Deepgram · Aura 2", "deepgram", "aura-2-orion-en",
           note="$200 free credit. Key: deepgram"),
    Engine("elevenlabs", "ElevenLabs · Flash v2.5", "elevenlabs", "eleven_flash_v2_5", "JBFqnCBsd6RMkjVDRZzb",
           note="Key: elevenlabs"),
    Engine("nvidia", "NVIDIA Magpie TTS (gRPC only, not HTTP)", "unavailable"),
)

STT_FALLBACK_ORDER = ["groq", "nvidia", "deepgram", "openai", "assemblyai", "google_cloud", "azure", "elevenlabs", "local"]
TTS_FALLBACK_ORDER = ["edge_tts", "omnivoice", "piper", "groq", "openai", "deepgram", "elevenlabs", "system"]


def _engine(engines: tuple[Engine, ...], engine_id: str, settings: dict[str, Any]) -> tuple[Engine, str] | None:
    """The engine and its base URL. Custom OpenAI-compatible endpoints are accepted by their provider id."""
    for engine in engines:
        if engine.id == engine_id:
            base = next((s.base_url or "" for s in all_specs(settings) if s.id == engine_id), "")
            return engine, base
    for spec in all_specs(settings):
        if spec.id == engine_id and spec.kind == "openai" and spec.base_url:
            return Engine(spec.id, spec.label, "openai"), spec.base_url
    return None


def catalogue(settings: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """What the Settings screen offers, and which engines have a key saved."""
    cloud_ok = settings.get("privacy_mode") != "local"

    def rows(engines: tuple[Engine, ...]) -> list[dict[str, Any]]:
        out = [{"id": e.id, "label": e.label, "note": e.note, "model": e.model, "voice": e.voice,
                "ready": e.kind in ("local", "omnivoice", "edge_tts", "piper") or (e.kind != "unavailable" and cloud_ok and secrets.has_key(e.id)),
                "selectable": e.kind != "unavailable"} for e in engines]
        known = {e.id for e in engines}
        for spec in all_specs(settings):
            if spec.id not in known and spec.id in (settings.get("custom_providers") or {}):
                out.append({"id": spec.id, "label": f"{spec.label} (custom endpoint)", "note": "OpenAI-compatible audio API",
                            "model": "", "voice": "", "selectable": True,
                            "ready": (spec.local or cloud_ok) and (not spec.needs_key or secrets.has_key(spec.id))})
        return out

    return {"stt": rows(STT_ENGINES), "tts": rows(TTS_ENGINES)}


def to_wav(pcm: Any, rate: int = SAMPLE_RATE) -> bytes:
    """int16 mono samples (numpy array or bytes) → a WAV file in memory."""
    data = pcm if isinstance(pcm, bytes | bytearray) else pcm.astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(data)
    return buf.getvalue()


def _check(response: Any, what: str) -> Any:
    if response.status_code >= 400:
        raise RuntimeError(f"{what} failed ({response.status_code}): {secrets.redact(response.text[:200])}")
    return response


_riva_lock = threading.Lock()
_riva_services: dict[tuple[str, str], Any] = {}  # (function id, key) -> a connected service, kept warm


def _transcribe_riva(pcm: Any, key: str, model: str) -> str:
    """One utterance through NVIDIA's hosted speech service (gRPC)."""
    if not key:
        raise RuntimeError("no key saved for nvidia")
    function_id = NVIDIA_STT_FUNCTIONS.get(model, model)
    if not re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", function_id):
        raise RuntimeError(f"unknown NVIDIA speech model: {model}")
    try:
        import riva.client
        from riva.client.proto import riva_asr_pb2
    except ImportError as exc:
        raise RuntimeError("the NVIDIA speech client is not installed (uv sync)") from exc
    with _riva_lock:
        service = _riva_services.get((function_id, key))
        if service is None:
            auth = riva.client.Auth(uri=NVIDIA_SPEECH_HOST, use_ssl=True, metadata_args=[
                ["function-id", function_id], ["authorization", f"Bearer {key}"]])
            service = _riva_services[(function_id, key)] = riva.client.ASRService(auth)
    config = riva.client.RecognitionConfig(
        encoding=riva.client.AudioEncoding.LINEAR_PCM, sample_rate_hertz=SAMPLE_RATE, audio_channel_count=1,
        language_code="en-US", max_alternatives=1, enable_automatic_punctuation=True)
    audio = pcm if isinstance(pcm, bytes | bytearray) else pcm.astype("<i2").tobytes()
    try:
        response = service.stub.Recognize(riva_asr_pb2.RecognizeRequest(config=config, audio=bytes(audio)),
                                          metadata=service.auth.get_auth_metadata(), timeout=TIMEOUT_S)
    except Exception as exc:
        with _riva_lock:
            _riva_services.pop((function_id, key), None)  # reconnect next time
        details = getattr(exc, "details", None)  # gRPC errors carry the server's own message here
        detail = (details() if callable(details) else "") or str(exc)
        raise RuntimeError(f"NVIDIA transcription failed: {secrets.redact(str(detail))[:200]}") from exc
    return " ".join(r.alternatives[0].transcript.strip() for r in response.results if r.alternatives).strip()


def _transcribe_one(pcm: Any, engine_id: str, settings: dict[str, Any], model: str = "",
                    client: Any = None) -> str:
    """Send one utterance to a single engine. Raises on any failure."""
    found = _engine(STT_ENGINES, engine_id, settings)
    if found is None or found[0].kind in ("local", "unavailable"):
        raise RuntimeError(f"{engine_id} is not a cloud speech-to-text engine")
    if settings.get("privacy_mode") == "local":
        raise RuntimeError("privacy mode is local-only")
    engine, base = found
    key = secrets.get_key(engine.id)
    model = model or engine.model
    if engine.kind == "riva":
        return _transcribe_riva(pcm, key or "", model)
    wav = to_wav(pcm)
    http = client or httpx.Client(timeout=TIMEOUT_S)
    try:
        if engine.kind == "openai":
            if not key and engine.id not in ("groq",):
                raise RuntimeError(f"no key saved for {engine.id}")
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            r = _check(http.post(base.rstrip("/") + "/audio/transcriptions", headers=headers,
                                 files={"file": ("request.wav", wav, "audio/wav")},
                                 data={"model": model or "whisper-1", "language": "en", "response_format": "json"}),
                       "transcription")
            return str(r.json().get("text", "")).strip()
        if engine.kind == "deepgram":
            if not key:
                raise RuntimeError("no key saved for deepgram")
            r = _check(http.post("https://api.deepgram.com/v1/listen", headers={"Authorization": f"Token {key}",
                                 "Content-Type": "audio/wav"}, params={"model": model, "smart_format": "true",
                                                                         "language": "en"}, content=wav),
                       "transcription")
            return str(r.json()["results"]["channels"][0]["alternatives"][0].get("transcript", "")).strip()
        if engine.kind == "elevenlabs":
            if not key:
                raise RuntimeError("no key saved for elevenlabs")
            r = _check(http.post("https://api.elevenlabs.io/v1/speech-to-text", headers={"xi-api-key": key},
                                 files={"file": ("request.wav", wav, "audio/wav")},
                                 data={"model_id": model, "language_code": "en"}), "transcription")
            return str(r.json().get("text", "")).strip()
        if engine.kind == "assemblyai":
            if not key:
                raise RuntimeError("no key saved for assemblyai")
            upload_r = _check(http.post("https://api.assemblyai.com/v2/upload",
                                        headers={"Authorization": key, "Content-Type": "application/octet-stream"},
                                        content=wav), "upload")
            upload_url = upload_r.json()["upload_url"]
            r = _check(http.post("https://api.assemblyai.com/v2/transcript",
                                 headers={"Authorization": key},
                                 json={"audio_url": upload_url, "language_code": "en"}), "transcription")
            tid = r.json()["id"]
            import time
            for _ in range(60):
                time.sleep(1)
                poll = http.get(f"https://api.assemblyai.com/v2/transcript/{tid}",
                                headers={"Authorization": key})
                data = poll.json()
                if data.get("status") == "completed":
                    return str(data.get("text", "")).strip()
                if data.get("status") == "error":
                    raise RuntimeError(f"AssemblyAI error: {data.get('error', 'unknown')}")
            raise RuntimeError("AssemblyAI transcription timed out")
        if engine.kind == "google_cloud":
            raise RuntimeError("Google Cloud Speech requires the google-cloud-speech SDK (install separately)")
        if engine.kind == "azure":
            raise RuntimeError("Azure Speech requires the azure-cognitiveservices-speech SDK (install separately)")
        raise RuntimeError(f"unsupported STT engine kind: {engine.kind}")
    finally:
        if client is None:
            http.close()


def transcribe(pcm: Any, engine_id: str, settings: dict[str, Any], model: str = "",
               client: Any = None) -> str:
    """Transcribe with automatic fallback through the chain."""
    if settings.get("privacy_mode") == "local":
        found = _engine(STT_ENGINES, engine_id, settings)
        if found and found[0].kind not in ("local",):
            raise RuntimeError("privacy mode is local-only")
    errors = []
    engines_to_try = [engine_id] + [e for e in STT_FALLBACK_ORDER if e != engine_id]
    for eid in engines_to_try:
        is_primary = eid == engine_id
        if eid == "local":
            continue
        found = _engine(STT_ENGINES, eid, settings)
        if found is None or found[0].kind in ("unavailable",):
            if is_primary:
                raise RuntimeError(f"{eid} is not a cloud speech-to-text engine")
            continue
        if found[0].kind != "local" and settings.get("privacy_mode") == "local":
            continue
        if not is_primary:
            key = secrets.get_key(eid)
            if found[0].kind not in ("local", "edge_tts", "piper") and not key and eid not in ("groq",):
                continue
        try:
            result = _transcribe_one(pcm, eid, settings, model if is_primary else "", client)
            if result:
                if not is_primary:
                    log.info("STT fallback: %s → %s succeeded", engine_id, eid)
                return result
        except Exception as exc:
            if is_primary:
                raise
            errors.append(f"{eid}: {exc}")
            log.debug("STT %s failed, trying next: %s", eid, exc)
    raise RuntimeError(f"all STT engines failed: {'; '.join(errors)}")


_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def clean_speech_text(text: str) -> str:
    """Normalise markdown assistant text into crisp spoken prose."""
    cleaned = _CODE_BLOCK_RE.sub(" Code block omitted. ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"[*_#>~]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def split_sentences(text: str, *, min_chars: int = 18, max_chars: int = 240) -> list[str]:
    """Split text into speakable sentence/clause chunks for low-latency streaming TTS."""
    prose = clean_speech_text(text)
    if not prose:
        return []
    raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(prose) if p.strip()]
    chunks: list[str] = []
    for part in raw_parts:
        while len(part) > max_chars:
            cut = part.rfind(", ", 0, max_chars)
            if cut < min_chars:
                cut = part.rfind("; ", 0, max_chars)
            if cut < min_chars:
                cut = part.rfind(" ", 0, max_chars)
            if cut < min_chars:
                cut = max_chars
            head = part[:cut].strip(" ,;")
            if head:
                chunks.append(head)
            part = part[cut:].strip(" ,;")
        if chunks and len(chunks[-1]) < min_chars and len(chunks[-1]) + 1 + len(part) <= max_chars:
            chunks[-1] = f"{chunks[-1]} {part}"
        elif part:
            chunks.append(part)
    if len(chunks) >= 2 and len(chunks[-1]) < min_chars and len(chunks[-2]) + 1 + len(chunks[-1]) <= max_chars:
        chunks[-2] = f"{chunks[-2]} {chunks[-1]}"
        chunks.pop()
    return chunks


def _edge_rate(rate: float) -> str | None:
    clamped = max(0.5, min(2.0, float(rate)))
    if abs(clamped - 1.0) <= 0.02:
        return None
    pct = round((clamped - 1.0) * 100)
    return f"{pct:+d}%"


def _synthesize_edge_tts(text: str, voice: str = "en-US-GuyNeural", rate: float = 1.0) -> bytes:
    """Free Microsoft Edge TTS — no key needed, 400+ voices."""
    import asyncio
    import tempfile

    rate_arg = _edge_rate(rate)

    async def _gen() -> bytes:
        import edge_tts

        kwargs = {"rate": rate_arg} if rate_arg else {}
        comm = edge_tts.Communicate(text, voice or "en-US-GuyNeural", **kwargs)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            tmp = f.name
        await comm.save(tmp)
        import subprocess
        wav_tmp = tmp.replace(".mp3", ".wav")
        try:
            subprocess.run(["ffmpeg", "-y", "-i", tmp, "-ar", "24000", "-ac", "1", wav_tmp],
                           capture_output=True, timeout=10)
            data = Path(wav_tmp).read_bytes()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            data = Path(tmp).read_bytes()
        finally:
            Path(tmp).unlink(missing_ok=True)
            Path(wav_tmp).unlink(missing_ok=True)
        return data

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(lambda: asyncio.run(_gen())).result(timeout=30)
    return asyncio.run(_gen())


def _synthesize_piper(text: str, model: str = "en_US-lessac-medium") -> bytes:
    """Local neural TTS using Piper (ONNX). No key needed."""
    try:
        from piper import PiperVoice
        voice = PiperVoice.load(model)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(voice.config.sample_rate)
            for audio_bytes in voice.synthesize_stream_raw(text):
                out.writeframes(audio_bytes)
        return buf.getvalue()
    except ImportError:
        raise RuntimeError("piper-tts not installed")
    except Exception as exc:
        raise RuntimeError(f"piper failed: {exc}")


def _synthesize_omnivoice(text: str, voice: str = "", rate: float = 1.0) -> bytes:
    """Synthesize speech using local CUDA OmniVoice isolated subprocess when resources permit."""
    from .resources import (
        HardwareMonitor,
        ModelLifecycleManager,
        ProfileEngine,
        WorkloadScheduler,
        omnivoice_bridge,
    )
    from .tools import context as tool_context

    hub = getattr(tool_context, "_hub", None)
    rm = getattr(hub, "rm", None) if hub is not None else None
    if rm is not None:
        snap = rm.sample_hardware()
        sched = rm.scheduler
        lifecycle = rm.lifecycle
    else:
        mon = HardwareMonitor()
        snap = mon.sample()
        sched = WorkloadScheduler(ProfileEngine())
        sched.update(snap)
        lifecycle = ModelLifecycleManager()
    return omnivoice_bridge.synthesize_wav(
        text,
        voice=voice,
        rate=rate,
        scheduler=sched,
        snapshot=snap,
        lifecycle=lifecycle,
    )


def _synthesize_one(text: str, engine_id: str, settings: dict[str, Any], model: str = "", voice: str = "",
                    client: Any = None, *, rate: float = 1.0) -> bytes:
    """Synthesize with a single engine. Raises on failure."""
    found = _engine(TTS_ENGINES, engine_id, settings)
    if found is None or found[0].kind in ("unavailable",):
        raise RuntimeError(f"{engine_id} is not available")
    engine, base = found

    if engine.kind == "edge_tts":
        return _synthesize_edge_tts(text, voice or engine.voice, rate=rate)
    if engine.kind == "omnivoice":
        return _synthesize_omnivoice(text, voice=voice or engine.voice, rate=rate)
    if engine.kind == "piper":
        return _synthesize_piper(text, model or engine.model)
    if engine.kind == "local":
        raise RuntimeError("use the system fallback for local voice")

    if settings.get("privacy_mode") == "local":
        raise RuntimeError("privacy mode is local-only")
    key = secrets.get_key(engine.id)
    model, voice = model or engine.model, voice or engine.voice
    http = client or httpx.Client(timeout=TIMEOUT_S)
    try:
        if engine.kind == "openai":
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            body: dict[str, Any] = {
                "model": model,
                "voice": voice or "alloy",
                "input": text,
                "response_format": "wav",
            }
            if abs(float(rate) - 1.0) > 0.02:
                body["speed"] = max(0.25, min(4.0, float(rate)))
            r = _check(http.post(base.rstrip("/") + "/audio/speech", headers=headers, json=body), "speech")
            return bytes(r.content)
        if engine.kind == "deepgram":
            if not key:
                raise RuntimeError("no key saved for deepgram")
            r = _check(http.post("https://api.deepgram.com/v1/speak", headers={"Authorization": f"Token {key}"},
                                 params={"model": voice or model, "encoding": "linear16", "container": "wav",
                                         "sample_rate": "24000"}, json={"text": text}), "speech")
            return bytes(r.content)
        if engine.kind == "elevenlabs":
            if not key:
                raise RuntimeError("no key saved for elevenlabs")
            r = _check(http.post(f"https://api.elevenlabs.io/v1/text-to-speech/{voice}",
                                 headers={"xi-api-key": key}, params={"output_format": "pcm_16000"},
                                 json={"text": text, "model_id": model}), "speech")
            return to_wav(bytes(r.content), 16000)
        raise RuntimeError(f"unsupported TTS engine kind: {engine.kind}")
    finally:
        if client is None:
            http.close()


def synthesize(text: str, engine_id: str, settings: dict[str, Any], model: str = "", voice: str = "",
               client: Any = None, *, rate: float = 1.0) -> bytes:
    """Synthesize with automatic fallback through the chain."""
    errors = []
    engines_to_try = [engine_id] + [e for e in TTS_FALLBACK_ORDER if e != engine_id]
    for eid in engines_to_try:
        if eid == "system":
            continue
        found = _engine(TTS_ENGINES, eid, settings)
        if found is None or found[0].kind in ("unavailable",):
            continue
        if found[0].kind not in ("local", "edge_tts", "piper", "omnivoice") and settings.get("privacy_mode") == "local":
            continue
        try:
            result = _synthesize_one(
                text,
                eid,
                settings,
                model if eid == engine_id else "",
                voice if eid == engine_id else "",
                client,
                rate=rate,
            )
            if result:
                if eid != engine_id:
                    log.info("TTS fallback: %s → %s succeeded", engine_id, eid)
                return result
        except Exception as exc:
            errors.append(f"{eid}: {exc}")
            log.debug("TTS %s failed, trying next: %s", eid, exc)
    raise RuntimeError(f"all TTS engines failed: {'; '.join(errors)}")


_play_lock = threading.Lock()


def play(wav: bytes, *, abort_event: threading.Event | None = None) -> None:
    """Play a WAV through the default output and wait for it to finish."""
    from . import host

    with _play_lock:
        host.play_wav(wav, abort_event=abort_event)


def say(text: str, settings: dict[str, Any], fallback: Any, *, rate: float | None = None) -> None:
    """Speak with the chosen engine without blocking; any failure falls back to the system voice."""
    voice_cfg = settings.get("voice") or {}
    engine_id = str(voice_cfg.get("tts_engine") or "system")
    effective_rate = float(rate if rate is not None else voice_cfg.get("tts_rate", 1.0) or 1.0)
    if engine_id == "system" or not text.strip():
        fallback()
        return

    def run() -> None:
        try:
            play(synthesize(
                text[:900],
                engine_id,
                settings,
                str(voice_cfg.get("tts_cloud_model") or ""),
                str(voice_cfg.get("tts_cloud_voice") or ""),
                rate=effective_rate,
            ))
        except Exception as exc:  # noqa: BLE001 - never leave the user without an answer
            log.warning("cloud voice failed, using the system voice: %s", secrets.redact(str(exc))[:200])
            fallback()

    threading.Thread(target=run, name="jarvis-cloud-voice", daemon=True).start()
