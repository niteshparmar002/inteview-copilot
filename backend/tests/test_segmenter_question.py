import numpy as np
import pytest

from app.question import TurnBuffer, detect
from app.stt.segmenter import RATE, Segmenter


def tone(ms, amp=0.3, f=220):
    n = RATE * ms // 1000
    return (amp * np.sin(2 * np.pi * f * np.arange(n) / RATE)).astype(np.float32)


def speechlike(ms, amp=0.3):
    """Syllable-like bursts (200 ms voiced / 80 ms dip) — real speech has dips."""
    out = np.concatenate([np.concatenate([tone(200, amp, f=180 + 40 * (i % 4)), tone(80, amp * 0.05)]) for i in range(ms // 280 + 1)])
    return out[: RATE * ms // 1000]


def noise(ms, amp=0.01, seed=0):
    return (np.random.default_rng(seed).standard_normal(RATE * ms // 1000) * amp).astype(np.float32)


def run(seg, audio, chunk_ms=100):
    out, n = [], RATE * chunk_ms // 1000
    for i in range(0, len(audio), n):
        out += seg.feed(audio[i:i + n], i * 1_000_000 // RATE)
    return out


def test_two_utterances_with_timing():
    audio = np.concatenate([noise(1000), speechlike(1500), noise(1200), speechlike(800), noise(1500)])
    events = run(Segmenter(), audio)
    finals = [e for e in events if e.kind == "final"]
    assert len(finals) == 2
    # First utterance starts ~1.0 s (pre-roll may move it a little earlier) and lasts ~1.5 s.
    assert 650_000 <= finals[0].start_us <= 1_050_000
    assert 1_300_000 <= finals[0].end_us - finals[0].start_us <= 2_300_000
    assert 3_300_000 <= finals[1].start_us <= 3_800_000


def test_partials_during_long_speech_and_max_length():
    events = run(Segmenter(), np.concatenate([noise(500), speechlike(25_000), noise(1500)]))
    partials = [e for e in events if e.kind == "partial"]
    finals = [e for e in events if e.kind == "final"]
    assert len(partials) >= 8
    assert len(finals) == 2  # split at the 20 s cap, then the remainder
    assert max(len(f.audio) for f in finals) <= RATE * 20.1


def test_ignores_noise_and_short_clicks():
    audio = np.concatenate([noise(3000, amp=0.05), tone(90, amp=0.5), noise(2000, amp=0.05)])
    assert [e for e in run(Segmenter(), audio) if e.kind == "final"] == []


def test_speech_in_loud_room_still_detected():
    room = noise(6000, amp=0.03, seed=1)
    room[RATE * 2: RATE * 4] += speechlike(2000, amp=0.3)
    finals = [e for e in run(Segmenter(), room) if e.kind == "final"]
    assert len(finals) == 1


def test_discontinuity_flushes():
    seg = Segmenter()
    run(seg, np.concatenate([noise(500), tone(1000)]))
    out = seg.feed(noise(100), 10_000_000, discontinuity=True)
    assert [e.kind for e in out] == ["final"]


@pytest.mark.parametrize("text", [
    "Tell me about yourself.",
    "So, what is the difference between a process and a thread?",
    "Can you walk me through how you'd design a URL shortener",
    "Great. Now, how would you scale that to a million users?",
    "Explain how Django's ORM handles N+1 queries.",
    "¿Cuál es tu mayor fortaleza?",
    "あなたの強みは何ですか？",
    "I'd like to hear about a time you disagreed with your manager.",
    "Describe your experience with PostgreSQL indexing.",
])
def test_detects_questions(text):
    assert detect(text).is_question, detect(text)


@pytest.mark.parametrize("text", [
    "Okay.", "That makes sense, thanks.", "Can you hear me?", "How are you doing today?",
    "Let me share my screen.", "Great, so we're a team of eight engineers building payments infrastructure.",
    "Hi there!",
])
def test_ignores_non_questions(text):
    assert not detect(text).is_question, detect(text)


def test_turn_buffer_joins_segments():
    t = TurnBuffer()
    t.add("We use Kafka heavily.", 1, 0, 1000)
    t.add("How would you handle exactly-once delivery?", 2, 1200, 3000)
    assert t.text == "We use Kafka heavily. How would you handle exactly-once delivery?"
    assert t.segment_ids == [1, 2] and (t.start_ms, t.end_ms) == (0, 3000)
    assert detect(t.text).is_question
