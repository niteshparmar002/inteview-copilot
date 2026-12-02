"""Real faster-whisper run on synthesized speech (opt-in; downloads the model).

    IC_REAL_STT=<dir with q_en.wav s_en.wav q_es.wav> pytest tests/test_real_stt.py -s
"""

import os
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.main import build_context

from .conftest import TOKEN, wait_for
from .fakes import FakeOllama
from .test_live_mock import stream_audio
from .test_segmenter_question import noise

WAVS = os.environ.get("IC_REAL_STT")
pytestmark = pytest.mark.skipif(not WAVS, reason="set IC_REAL_STT to a folder of 16 kHz test WAVs")


def load(name):
    with wave.open(str(Path(WAVS) / name)) as w:
        assert w.getframerate() == 16_000 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32767


def test_real_transcription_language_detection_and_questions(tmp_path):
    models = Path(os.environ.get("IC_MODELS_DIR", tmp_path / "data"))
    fake = FakeOllama()
    ctx = build_context(models, TOKEN, llm_transport=fake.transport())
    s = ctx.settings.get()
    s.ai.ollama.model = "llama3.2:3b"
    ctx.settings.save(s)
    events = []
    orig = ctx.hub.publish

    async def spy(t, d=None):
        events.append((t, d))
        await orig(t, d)

    ctx.hub.publish = spy
    ctx.live.publish = spy  # LiveManager captured the original at construction
    with TestClient(create_app(ctx)) as client:
        client.headers["Authorization"] = f"Bearer {TOKEN}"
        client.post("/live/start", json={"sources": ["mic", "system"]})
        t0 = time.monotonic()
        wait_for(lambda: ctx.whisper.state == "ready", timeout=600)
        print(f"\nmodel ready after {time.monotonic() - t0:.1f}s: {ctx.whisper.status()}")
        audio = np.concatenate([noise(800), load("q_en.wav"), noise(2000), load("s_en.wav"), noise(2000), load("q_es.wav"), noise(2000)])
        t1 = time.monotonic()
        stream_audio(client, "system", audio)
        finals = wait_for(lambda: (f := [d for t, d in events if t == "transcript.final" and not d["empty"]]) and len(f) >= 3 and f, timeout=120)
        print(f"transcribed {len(audio) / 16000:.1f}s of audio in {time.monotonic() - t1:.1f}s")
        for f in finals:
            print(f"  [{f['language']}] {f['startMs']:>6}-{f['endMs']:<6} {f['text']}")
        qs = wait_for(lambda: (q := [d for t, d in events if t in ("question.detected", "turn.ignored")]) and len(q) >= 3 and q, timeout=30)
        for q in qs:
            print(f"  question={q['isQuestion']} ({q['reason']}): {q['text']}")
        client.post("/live/stop")

    texts = [f["text"].lower() for f in finals]
    assert "rate limiter" in texts[0] or "rate limit" in texts[0]
    assert "payments" in texts[1]
    assert finals[2]["language"] == "es" and "tupla" in texts[2]
    assert [q["isQuestion"] for q in qs[:3]] == [True, False, True]
    assert any(t == "answer.done" for t, _ in events)
