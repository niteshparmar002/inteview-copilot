import collections
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.main import build_context

from .fakes import FakeOllama, mock_json_handler

TOKEN = "test-token"


class FakeWhisper:
    """Stands in for faster_whisper.WhisperModel; returns queued texts."""

    def __init__(self):
        self.texts = collections.deque()
        self.calls = 0

    def __call__(self, model, device, compute_type):  # loader signature
        self.loaded = (model, device, compute_type)
        return self

    def transcribe(self, audio, **kw):
        self.calls += 1
        self.last_kwargs = kw
        text = self.texts[0] if self.texts else ""
        if self.texts and kw.get("final", True):
            pass
        seg = SimpleNamespace(text=text, no_speech_prob=0.01, avg_logprob=-0.2)
        return iter([seg] if text else []), SimpleNamespace(language="en", language_probability=0.99)


@pytest.fixture()
def fake_ollama():
    return FakeOllama(json_handler=mock_json_handler())


@pytest.fixture()
def fake_whisper():
    return FakeWhisper()


@pytest.fixture()
def ctx(tmp_path, fake_ollama, fake_whisper):
    c = build_context(tmp_path, TOKEN, whisper_loader=fake_whisper, llm_transport=fake_ollama.transport())
    s = c.settings.get()
    s.ai.ollama.model = "llama3.2:3b"
    c.settings.save(s)
    yield c
    c.db.close()


@pytest.fixture()
def client(ctx):
    with TestClient(create_app(ctx)) as c:
        c.headers["Authorization"] = f"Bearer {TOKEN}"
        yield c


def wait_for(fn, timeout=8.0, interval=0.05):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = fn()
        if v:
            return v
        time.sleep(interval)
    raise AssertionError("condition not met in time")
