"""Decoder for audio chunk frames streamed from the Tauri shell.

Mirror of `src-tauri/src/audio/types.rs` (`AudioChunk::encode`). Audio is
16 kHz mono signed 16-bit PCM; mic and system audio arrive as separate
sources and are aligned by `start_us` (shared session clock).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"ICA1"
HEADER = struct.Struct("<4sBBBBQQQII")  # 40 bytes
SOURCES = {0: "mic", 1: "system"}


@dataclass(frozen=True)
class AudioFrame:
    source: str
    seq: int
    start_us: int
    wall_clock_ms: int
    sample_rate: int
    discontinuity: bool
    samples: np.ndarray  # int16

    @property
    def duration_us(self) -> int:
        return len(self.samples) * 1_000_000 // self.sample_rate

    def as_float32(self) -> np.ndarray:
        """Normalised to [-1, 1] — the input format faster-whisper expects."""
        return self.samples.astype(np.float32) / 32767.0


class FrameError(ValueError):
    pass


def decode_frame(data: bytes) -> AudioFrame:
    if len(data) < HEADER.size:
        raise FrameError("frame too short")
    magic, version, source, flags, _, seq, start_us, wall_ms, rate, n = HEADER.unpack_from(data)
    if magic != MAGIC or version != 1:
        raise FrameError("unknown frame format")
    if source not in SOURCES:
        raise FrameError(f"unknown source {source}")
    if len(data) != HEADER.size + 2 * n:
        raise FrameError("frame length mismatch")
    samples = np.frombuffer(data, dtype="<i2", offset=HEADER.size, count=n)
    return AudioFrame(SOURCES[source], seq, start_us, wall_ms, rate, bool(flags & 1), samples)


def encode_frame(source: str, seq: int, start_us: int, samples: np.ndarray, *, wall_clock_ms: int = 0,
                 sample_rate: int = 16_000, discontinuity: bool = False) -> bytes:
    """Inverse of `decode_frame` (used by tests and tools)."""
    src = {v: k for k, v in SOURCES.items()}[source]
    pcm = np.asarray(samples)
    if pcm.dtype != np.int16:
        pcm = (np.clip(pcm, -1, 1) * 32767).round().astype("<i2")
    return HEADER.pack(MAGIC, 1, src, int(discontinuity), 0, seq, start_us, wall_clock_ms, sample_rate, len(pcm)) + pcm.astype("<i2").tobytes()
