"""Cross-platform audio input/output discovery, selection, and disconnect detection."""

from __future__ import annotations

import logging
from typing import Any

from .interfaces import AudioDeviceInfo, DeviceKind

log = logging.getLogger(__name__)

_HOST_API_PRIORITY = (
    "wasapi",
    "core audio",
    "directsound",
    "mme",
    "alsa",
    "pulse",
)


def _import_sd(sd_mod: Any = None) -> Any:
    if sd_mod is not None:
        return sd_mod
    import sounddevice as sd

    return sd


def _host_api_names(sd: Any) -> dict[int, str]:
    fn = getattr(sd, "query_hostapis", None)
    if fn is None:
        return {}
    try:
        rows = fn()
        if isinstance(rows, dict):
            return {0: str(rows.get("name", ""))}
        return {idx: str(row.get("name", "")) for idx, row in enumerate(rows)}
    except (OSError, RuntimeError, TypeError, ValueError):
        return {}


def _api_rank(name: str) -> int:
    low = name.lower()
    for i, hint in enumerate(_HOST_API_PRIORITY):
        if hint in low:
            return i
    return len(_HOST_API_PRIORITY)


def _default_indices(sd: Any) -> tuple[int | None, int | None]:
    raw = getattr(getattr(sd, "default", None), "device", None)
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        in_idx = int(raw[0]) if raw[0] is not None and int(raw[0]) >= 0 else None
        out_idx = int(raw[1]) if raw[1] is not None and int(raw[1]) >= 0 else None
        return in_idx, out_idx
    return None, None


def _collect_kind(
    raw_devices: list[dict[str, Any]],
    kind: DeviceKind,
    default_idx: int | None,
    api_names: dict[int, str],
) -> list[dict[str, Any]]:
    chan_key = "max_input_channels" if kind == "input" else "max_output_channels"
    deduped: dict[str, tuple[int, AudioDeviceInfo]] = {}
    for idx, row in enumerate(raw_devices):
        chans = int(row.get(chan_key) or 0)
        if chans <= 0:
            continue
        name = str(row.get("name") or f"{kind}-{idx}").strip()
        api_id = int(row.get("hostapi") or 0)
        api_name = api_names.get(api_id, "")
        is_def = idx == default_idx
        info = AudioDeviceInfo(
            id=name,
            name=name,
            kind=kind,
            index=idx,
            is_default=is_def,
            channels=chans,
            sample_rate=float(row.get("default_samplerate") or 16000.0),
            host_api=api_name,
        )
        key = name.lower()
        rank = (-1 if is_def else _api_rank(api_name), idx)
        prev = deduped.get(key)
        if prev is None or rank < (prev[0], prev[1].index):
            deduped[key] = (rank[0], info)
    items = sorted((item for _, item in deduped.values()), key=lambda d: (not d.is_default, d.name.lower(), d.index))
    return [d.to_dict() for d in items]


def list_audio_devices(sd_mod: Any = None) -> dict[str, list[dict[str, Any]]]:
    """Return UI-friendly input and output audio device descriptors. Never raises."""
    try:
        sd = _import_sd(sd_mod)
        raw = list(sd.query_devices())
    except Exception:
        log.debug("audio device enumeration failed", exc_info=True)
        return {"inputs": [], "outputs": []}
    in_def, out_def = _default_indices(sd)
    apis = _host_api_names(sd)
    return {
        "inputs": _collect_kind(raw, "input", in_def, apis),
        "outputs": _collect_kind(raw, "output", out_def, apis),
    }


def resolve_device_index(selector: str | int | None, kind: DeviceKind, sd_mod: Any = None) -> int | None:
    """Resolve a user-chosen device name or index to a PortAudio device index, or None for system default."""
    if selector is None:
        return None
    text = str(selector).strip()
    if not text or text.lower() in ("default", "system"):
        return None
    try:
        sd = _import_sd(sd_mod)
        raw = list(sd.query_devices())
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        return None
    chan_key = "max_input_channels" if kind == "input" else "max_output_channels"
    apis = _host_api_names(sd)

    if text.isdigit():
        idx = int(text)
        if 0 <= idx < len(raw) and int(raw[idx].get(chan_key) or 0) > 0:
            return idx

    candidates: list[tuple[int, int, str]] = []
    for idx, row in enumerate(raw):
        if int(row.get(chan_key) or 0) <= 0:
            continue
        name = str(row.get("name") or "").strip()
        api_rank = _api_rank(apis.get(int(row.get("hostapi") or 0), ""))
        candidates.append((api_rank, idx, name))

    low = text.lower()
    exact = sorted((r, i) for r, i, name in candidates if name.lower() == low)
    if exact:
        return exact[0][1]
    partial = sorted((r, i) for r, i, name in candidates if low in name.lower())
    if partial:
        return partial[0][1]
    return None


_DISCONNECT_HINTS = (
    "invalid device",
    "invalid input device",
    "invalid output device",
    "device unavailable",
    "unanticipated host error",
    "stream is stopped",
    "audio endpoint",
    "no microphone",
    "device not found",
    "error opening",
    "disconnected",
)


def is_device_disconnect_error(exc: BaseException) -> bool:
    """Return True when an exception indicates a missing, unplugged, or broken audio endpoint."""
    cls_name = type(exc).__name__.lower()
    if "portaudio" in cls_name:
        return True
    low = str(exc).lower()
    return any(hint in low for hint in _DISCONNECT_HINTS)
