"""Transcript store: the ordered, de-duplicated record of what was said.

Final segments are checked before they are stored or used for questions:

* **Re-delivery:** the same utterance id arriving twice.
* **Repeat:** same source, overlapping in time, (nearly) the same words.
* **Echo:** without headphones the mic also picks up the interviewer. A mic
  segment that overlaps an interviewer segment in time and repeats its words
  is the interviewer, not the candidate. Whichever copy arrives first, the
  mic copy is the one dropped (a mic copy that arrived first is reported in
  `remove` so the caller can retract it).

Segments are kept sorted by audio time (`start_ms`), not arrival time, so the
conversation context given to the AI preserves the real order even when
interviewer finals are transcribed before the candidate's.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

ECHO_WINDOW_MS = 1_500
ECHO_SIMILARITY = 0.72
REPEAT_SIMILARITY = 0.9
MIN_ECHO_WORDS = 3


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def similarity(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return 0.0
    ratio = SequenceMatcher(None, wa, wb, autojunk=False).ratio()
    # A partial echo (mic caught only part of the sentence) is still an echo.
    shorter, longer = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
    contained = sum(1 for w in shorter if w in set(longer)) / len(shorter)
    return max(ratio, contained if len(shorter) >= MIN_ECHO_WORDS else 0.0)


@dataclass
class Segment:
    source: str
    speaker: str
    text: str
    start_ms: int
    end_ms: int
    utterance_id: int
    segment_id: int | None = None

    def overlaps(self, start_ms: int, end_ms: int, slack_ms: int = 0) -> bool:
        return start_ms <= self.end_ms + slack_ms and end_ms >= self.start_ms - slack_ms


@dataclass
class Decision:
    accepted: bool
    reason: str | None = None  # "redelivered" | "repeat" | "echo"
    duplicate_of: Segment | None = None
    remove: list[Segment] = field(default_factory=list)  # earlier segments now known to be echoes


class TranscriptStore:
    def __init__(self, max_segments: int = 600, echo_suppression: bool = True):
        self.max_segments = max_segments
        self.echo_suppression = echo_suppression
        self._segments: list[Segment] = []  # sorted by start_ms
        self._ids: set[tuple[str, int]] = set()

    def __len__(self) -> int:
        return len(self._segments)

    def clear(self) -> None:
        self._segments.clear()
        self._ids.clear()

    def _nearby(self, start_ms: int, end_ms: int, slack: int) -> list[Segment]:
        return [s for s in self._segments[-80:] if s.overlaps(start_ms, end_ms, slack)]

    def check(self, source: str, text: str, start_ms: int, end_ms: int, utterance_id: int) -> Decision:
        if (source, utterance_id) in self._ids:
            return Decision(False, "redelivered")
        for s in self._nearby(start_ms, end_ms, 0):
            if s.source == source and similarity(s.text, text) >= REPEAT_SIMILARITY:
                return Decision(False, "repeat", s)
        if not self.echo_suppression or len(_words(text)) < MIN_ECHO_WORDS:
            return Decision(True)
        others = [s for s in self._nearby(start_ms, end_ms, ECHO_WINDOW_MS) if s.source != source]
        if source == "mic":
            for s in others:
                if s.source == "system" and similarity(s.text, text) >= ECHO_SIMILARITY:
                    return Decision(False, "echo", s)
            return Decision(True)
        # An interviewer segment arriving after its mic echo: retract the echo.
        echoes = [s for s in others if s.source == "mic" and len(_words(s.text)) >= MIN_ECHO_WORDS
                  and similarity(s.text, text) >= ECHO_SIMILARITY]
        return Decision(True, remove=echoes)

    def add(self, seg: Segment) -> None:
        keys = [s.start_ms for s in self._segments]
        self._segments.insert(bisect.bisect_right(keys, seg.start_ms), seg)
        self._ids.add((seg.source, seg.utterance_id))
        if len(self._segments) > self.max_segments:
            old = self._segments.pop(0)
            self._ids.discard((old.source, old.utterance_id))

    def remove(self, seg: Segment) -> None:
        if seg in self._segments:
            self._segments.remove(seg)

    def recent(self, max_chars: int = 2_500) -> list[tuple[str, str]]:
        """(speaker label, text) in audio-time order, newest last, within a budget."""
        out: list[tuple[str, str]] = []
        total = 0
        for s in reversed(self._segments):
            label = "Interviewer" if s.speaker == "interviewer" else "Candidate"
            total += len(s.text) + len(label) + 2
            if total > max_chars and out:
                break
            out.append((label, s.text))
        return list(reversed(out))
