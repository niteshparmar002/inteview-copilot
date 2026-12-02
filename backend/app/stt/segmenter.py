"""Streaming utterance segmentation with an adaptive energy VAD.

Each audio source has its own Segmenter. It turns a stream of 16 kHz PCM
frames into utterances:

* `partial` events while someone is speaking (for live captions), and
* one `final` event when they stop (silence ≥ `end_silence_ms`), when the
  utterance hits `max_utterance_ms`, or on a stream discontinuity.

The noise floor is tracked with minimum statistics (10th percentile of the
last ~5 s of window levels), so it works with quiet mics and noisy rooms
alike, and speech can't start until ~300 ms of audio has calibrated it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

RATE = 16_000
WIN = 480  # 30 ms analysis windows


@dataclass
class SegmenterConfig:
    end_silence_ms: int = 700
    min_speech_ms: int = 250
    pre_roll_ms: int = 300
    max_utterance_ms: int = 20_000
    partial_every_ms: int = 1_500
    threshold_db: float = 10.0  # above the noise floor
    min_level_db: float = -55.0
    noise_window_ms: int = 5_000
    calibration_ms: int = 300


@dataclass
class Utterance:
    kind: str  # "partial" | "final"
    audio: np.ndarray  # float32 [-1, 1]
    start_us: int
    end_us: int


def _db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return 20 * np.log10(rms) if rms > 1e-9 else -120.0


@dataclass
class Segmenter:
    cfg: SegmenterConfig = field(default_factory=SegmenterConfig)
    noise_db: float = -60.0
    _levels: deque = field(default_factory=lambda: deque(maxlen=167))
    _pending: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    _pending_start_us: int | None = None
    _pre: list[np.ndarray] = field(default_factory=list)
    _speech: list[np.ndarray] = field(default_factory=list)
    _speech_start_us: int = 0
    _in_speech: bool = False
    _voiced_run: int = 0
    _silence_run: int = 0
    _speech_samples: int = 0
    _voiced_samples: int = 0
    _last_partial_samples: int = 0

    @property
    def active(self) -> bool:
        return self._in_speech

    def reset(self) -> None:
        self._pending = np.zeros(0, np.float32)
        self._pending_start_us = None
        self._pre.clear()
        self._speech.clear()
        self._in_speech = False
        self._voiced_run = self._silence_run = self._speech_samples = self._voiced_samples = 0
        self._last_partial_samples = 0

    def flush(self) -> list[Utterance]:
        out = []
        if self._in_speech and self._voiced_samples * 1000 // RATE >= self.cfg.min_speech_ms:
            out.append(self._emit("final"))
        self.reset()
        return out

    def feed(self, samples: np.ndarray, start_us: int, discontinuity: bool = False) -> list[Utterance]:
        out: list[Utterance] = []
        if discontinuity:
            out += self.flush()
        if self._pending_start_us is None or not len(self._pending):
            self._pending_start_us = start_us
        self._pending = np.concatenate([self._pending, samples.astype(np.float32)])
        pre_max = max(1, self.cfg.pre_roll_ms * RATE // 1000 // WIN)
        while len(self._pending) >= WIN:
            win, self._pending = self._pending[:WIN], self._pending[WIN:]
            win_start = self._pending_start_us
            self._pending_start_us += WIN * 1_000_000 // RATE
            level = _db(win)
            if self._levels.maxlen != self.cfg.noise_window_ms // 30:
                self._levels = deque(self._levels, maxlen=max(10, self.cfg.noise_window_ms // 30))
            self._levels.append(level)
            calibrated = len(self._levels) * 30 >= self.cfg.calibration_ms
            if calibrated:
                self.noise_db = min(float(np.percentile(self._levels, 10)), -20.0)
            voiced = calibrated and level > max(self.noise_db + self.cfg.threshold_db, self.cfg.min_level_db)
            if not self._in_speech:
                self._pre.append(win)
                if len(self._pre) > pre_max:
                    self._pre.pop(0)
                self._voiced_run = self._voiced_run + 1 if voiced else 0
                if self._voiced_run >= 2:  # 60 ms of voice starts an utterance
                    self._in_speech = True
                    self._speech = list(self._pre)
                    self._speech_start_us = win_start - (len(self._pre) - 1) * WIN * 1_000_000 // RATE
                    self._speech_samples = sum(len(w) for w in self._speech)
                    self._voiced_samples = self._voiced_run * WIN
                    self._pre.clear()
                    self._silence_run = 0
                    self._last_partial_samples = 0
                continue
            self._speech.append(win)
            self._speech_samples += WIN
            if voiced:
                self._voiced_samples += WIN
                self._silence_run = 0
            else:
                self._silence_run += 1
            silence_ms = self._silence_run * WIN * 1000 // RATE
            length_ms = self._speech_samples * 1000 // RATE
            if silence_ms >= self.cfg.end_silence_ms or length_ms >= self.cfg.max_utterance_ms:
                if self._voiced_samples * 1000 // RATE >= self.cfg.min_speech_ms:
                    out.append(self._emit("final", trim_silence=silence_ms >= self.cfg.end_silence_ms))
                self.reset_utterance()
            elif (self._speech_samples - self._last_partial_samples) * 1000 // RATE >= self.cfg.partial_every_ms:
                self._last_partial_samples = self._speech_samples
                out.append(self._emit("partial"))
        return out

    def reset_utterance(self) -> None:
        self._speech.clear()
        self._in_speech = False
        self._voiced_run = self._silence_run = self._speech_samples = self._voiced_samples = 0

    def _emit(self, kind: str, trim_silence: bool = False) -> Utterance:
        audio = np.concatenate(self._speech) if self._speech else np.zeros(0, np.float32)
        if trim_silence:
            keep = len(audio) - max(0, self._silence_run - 6) * WIN  # keep ~180 ms of tail
            audio = audio[:keep]
        end_us = self._speech_start_us + len(audio) * 1_000_000 // RATE
        return Utterance(kind, audio, self._speech_start_us, end_us)
