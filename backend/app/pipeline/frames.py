"""Per-source frame guard: keeps each source's audio timeline strictly ordered.

The Rust engine numbers chunks per source (`seq`, restarting at 0 for each
capture session) and timestamps them on one session clock. Before audio
reaches the VAD we drop:

* repeated or out-of-order frames (`seq` not increasing), and
* the overlapping head of a frame whose start precedes the previous frame's
  end (possible after a device reconnect re-anchors the clock).

Each sample is therefore transcribed at most once, and timestamps stay
monotonic.
"""

from __future__ import annotations

import dataclasses

from ..audio_frames import AudioFrame


class FrameGuard:
    def __init__(self) -> None:
        self._last: dict[str, tuple[int, int]] = {}  # source → (seq, end_us)
        self.duplicates = 0
        self.trimmed = 0

    def reset(self) -> None:
        self._last.clear()

    def admit(self, f: AudioFrame) -> AudioFrame | None:
        last = self._last.get(f.source)
        if last is not None and f.seq != 0:
            last_seq, last_end = last
            if f.seq <= last_seq:
                self.duplicates += 1
                return None
            if f.start_us < last_end:
                overlap = (last_end - f.start_us) * f.sample_rate // 1_000_000
                if overlap >= len(f.samples):
                    self.duplicates += 1
                    self._last[f.source] = (f.seq, last_end)
                    return None
                self.trimmed += 1
                f = dataclasses.replace(f, samples=f.samples[overlap:], start_us=last_end)
        self._last[f.source] = (f.seq, f.start_us + f.duration_us)
        return f
