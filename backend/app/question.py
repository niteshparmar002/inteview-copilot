"""Interviewer-question detection.

Deterministic and fast (runs on every finished interviewer turn):
punctuation that Whisper emits for questions in most languages, plus
English interrogative / prompt phrasings ("walk me through…"), minus
small-talk and meeting logistics. The user can always trigger an answer
manually for anything the heuristic misses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

QUESTION_MARKS = ("?", "？", "؟", "¿")
WH = r"(what|why|how|when|where|which|who|whom|whose)"
AUX = r"(can|could|would|will|do|does|did|is|are|was|were|have|has|should|shall|may)"
PROMPTS = (
    r"tell (me|us)\b", r"walk (me|us) through", r"describe\b", r"explain\b", r"talk (me|us)? ?(about|through)",
    r"give (me|us) an? (example|overview|sense)", r"share (an?|some|your)", r"how would you", r"what would you",
    r"what('?s| is) the difference", r"compare\b", r"design (a|an)\b", r"implement\b", r"write (a|an|me)\b",
    r"let'?s (talk|discuss) about", r"i'?d like to (hear|know|understand)", r"i want to (hear|know|understand)",
    r"(could|can) you (please )?(elaborate|expand)",
)
SMALL_TALK = (
    r"^(hi|hello|hey)\b.{0,20}\??$", r"how are you( doing)?( today)?\??$", r"can you hear me", r"can you see my screen",
    r"are you (there|ready)\??$", r"is (my|the) (audio|video|mic)", r"do you have any questions for (me|us)\??$",
    r"shall we (start|begin)\??$", r"(am i|are you) on mute",
)


@dataclass(frozen=True)
class Detection:
    is_question: bool
    score: float
    reason: str


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def detect(text: str) -> Detection:
    t = _norm(text)
    words = t.split()
    # CJK text has no spaces: approximate "words" by characters.
    n_words = len(words) if len(words) > 1 else len(re.sub(r"\W", "", t)) // 2
    if n_words < 2:
        return Detection(False, 0.0, "too short")
    for pat in SMALL_TALK:
        if re.search(pat, t):
            return Detection(False, 0.1, "small talk")
    score, reasons = 0.0, []
    if any(m in text for m in QUESTION_MARKS):
        score += 0.6
        reasons.append("question mark")
    # Look at each sentence start — questions often follow a statement.
    for sent in re.split(r"(?<=[.!?。？])\s+", t):
        s = sent.strip()
        if re.match(rf"^(so,? |and |okay,? |ok,? |now,? |next,? )?{WH}\b", s):
            score += 0.5
            reasons.append("wh- word")
            break
        if re.match(rf"^(so,? |and |okay,? |ok,? |now,? )?{AUX} (you|we|i|it|there|they|this|that)\b", s):
            score += 0.45
            reasons.append("auxiliary inversion")
            break
    if any(re.search(p, t) for p in PROMPTS):
        score += 0.5
        reasons.append("interview prompt")
    if n_words < 4 and score < 1.0:
        score *= 0.6
    score = min(score, 1.0)
    return Detection(score >= 0.5, round(score, 2), ", ".join(reasons) or "statement")


class TurnBuffer:
    """Joins consecutive interviewer segments into one turn; the caller
    closes the turn after a pause (see LiveSession)."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.segment_ids: list[int] = []
        self.start_ms: int | None = None
        self.end_ms: int | None = None

    def add(self, text: str, segment_id: int | None, start_ms: int, end_ms: int) -> None:
        if not text.strip():
            return
        self.texts.append(text.strip())
        if segment_id is not None:
            self.segment_ids.append(segment_id)
        self.start_ms = start_ms if self.start_ms is None else self.start_ms
        self.end_ms = end_ms

    @property
    def text(self) -> str:
        return " ".join(self.texts)

    def __bool__(self) -> bool:
        return bool(self.texts)
