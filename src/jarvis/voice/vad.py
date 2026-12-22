"""Modular Voice Activity Detection (VAD) and debounced barge-in detection."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)


def frame_rms(pcm_frame: Any) -> float:
    """Compute RMS energy of a mono PCM frame without assuming array dtype."""
    import numpy as np

    arr = np.asarray(pcm_frame, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    if arr.max() <= 1.0 and arr.min() >= -1.0 and np.issubdtype(np.asarray(pcm_frame).dtype, np.floating):
        arr = arr * 32768.0
    return float(np.sqrt(np.mean(arr * arr)))


@dataclass(frozen=True)
class VADResult:
    is_speech: bool
    started: bool
    ended: bool
    rms: float


class EnergyVAD:
    """Adaptive RMS-threshold voice activity detector tuned for laptop microphones."""

    def __init__(
        self,
        *,
        start_frames: int = 2,
        end_frames: int = 6,
        min_rms: float = 22.0,
        noise_multiplier: float = 2.2,
    ) -> None:
        self.start_frames = max(1, int(start_frames))
        self.end_frames = max(1, int(end_frames))
        self.min_rms = float(min_rms)
        self.noise_multiplier = float(noise_multiplier)
        self.noise = 12.0
        self.active = False
        self._loud = 0
        self._quiet = 0

    def threshold(self) -> float:
        return max(self.min_rms, self.noise * self.noise_multiplier)

    def reset(self) -> None:
        self.active = False
        self._loud = 0
        self._quiet = 0

    def process(self, pcm_frame: Any, rms: float | None = None) -> VADResult:
        level = frame_rms(pcm_frame) if rms is None else float(rms)
        loud = level > self.threshold()
        started = False
        ended = False

        if not self.active:
            if loud:
                self._loud += 1
                if self._loud >= self.start_frames:
                    self.active = True
                    started = True
                    self._loud = 0
                    self._quiet = 0
            else:
                self._loud = 0
                self.noise += (level - self.noise) * 0.05
            return VADResult(is_speech=self.active, started=started, ended=ended, rms=level)

        if loud:
            self._quiet = 0
        else:
            self._quiet += 1
            if self._quiet >= self.end_frames:
                self.active = False
                ended = True
                self._quiet = 0
        return VADResult(is_speech=self.active, started=started, ended=ended, rms=level)

    def is_speech(self, pcm_frame: Any, sample_rate: int = 16000) -> bool:
        _ = sample_rate
        return self.process(pcm_frame).is_speech


class SileroOnnxVAD:
    """Optional ONNX/neural VAD adapter with transparent fallback to EnergyVAD."""

    def __init__(
        self,
        session: Any = None,
        *,
        threshold: float = 0.5,
        fallback: EnergyVAD | None = None,
    ) -> None:
        self.session = session
        self.threshold = float(threshold)
        self.fallback = fallback or EnergyVAD()

    def reset(self) -> None:
        self.fallback.reset()
        reset_fn = getattr(self.session, "reset_states", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:
                log.debug("silero reset failed", exc_info=True)

    def is_speech(self, pcm_frame: Any, sample_rate: int = 16000) -> bool:
        if self.session is None:
            return self.fallback.is_speech(pcm_frame, sample_rate=sample_rate)
        try:
            prob = float(self.session(pcm_frame, sample_rate))
            return prob >= self.threshold
        except (OSError, RuntimeError, TypeError, ValueError):
            log.debug("silero VAD inference failed, falling back to energy VAD", exc_info=True)
            return self.fallback.is_speech(pcm_frame, sample_rate=sample_rate)


class BargeInDetector:
    """Debounced speech-interruption gate active while JARVIS is speaking."""

    def __init__(
        self,
        on_barge_in: Callable[[float], None] | None = None,
        *,
        min_frames: int = 3,
        min_rms: float = 350.0,
        noise_multiplier: float = 4.0,
    ) -> None:
        self.on_barge_in = on_barge_in
        self.min_frames = max(1, int(min_frames))
        self.min_rms = float(min_rms)
        self.noise_multiplier = float(noise_multiplier)
        self.noise = 20.0
        self._loud = 0
        self._quiet = 0
        self._fired = False

    def reset(self) -> None:
        self._loud = 0
        self._quiet = 0
        self._fired = False

    def threshold(self) -> float:
        return max(self.min_rms, self.noise * self.noise_multiplier)

    def feed(self, pcm_frame: Any, rms: float | None = None) -> bool:
        level = frame_rms(pcm_frame) if rms is None else float(rms)
        if level > self.threshold():
            self._loud += 1
            self._quiet = 0
            if not self._fired and self._loud >= self.min_frames:
                self._fired = True
                if self.on_barge_in is not None:
                    self.on_barge_in(level)
                return True
            return False

        self._loud = 0
        self._quiet += 1
        self.noise += (level - self.noise) * 0.04
        if self._fired and self._quiet >= self.min_frames:
            self._fired = False
        return False
