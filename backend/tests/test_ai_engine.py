"""AI response engine: shared interface, temperature, timeouts, retries,
cancellation, health checks, usage, and answer-style prompts."""

import asyncio
import inspect
import json

import httpx
import pytest

from app.ai import LLMProvider, Message, ProviderError, ProviderManager, StreamResult
from app.ai.ollama_provider import OllamaProvider
from app.ai.openai_provider import OpenAIProvider, _learned_no_temperature
from app.ai.prompts import ANSWER_GUIDELINES, ANSWER_STYLES, NO_RESUME, live_answer_messages, style_of
from app.secrets import SecretVault
from app.settings import Settings, SettingsRepo

from .conftest import wait_for
from .fakes import FakeOllama, openai_sse

MSGS = [Message("system", "be brief"), Message("user", "hello")]


async def collect(agen):
    return "".join([d async for d in agen])


class Sleeps:
    def __init__(self):
        self.delays: list[float] = []

    async def __call__(self, s):
        self.delays.append(s)


def manager(ctx, transport, provider="ollama", **ai):
    repo = SettingsRepo(ctx.db)
    s = repo.get()
    s.ai.provider = provider
    s.ai.ollama.model = "llama3.2:3b"
    s.ai.openai.model = ai.pop("openai_model", "gpt-4.1-mini")
    s.privacy.cloud_consent = True
    for k, v in ai.items():
        setattr(s.ai, k, v)
    repo.save(s)
    vault = SecretVault()
    vault.set("openai", "sk-test")
    sleeps = Sleeps()
    return ProviderManager(repo, vault, transport=transport, sleep=sleeps), sleeps


# ── interface ────────────────────────────────────────────────────────────────

def test_both_providers_implement_the_same_interface():
    abstract = {n for n, v in inspect.getmembers(LLMProvider) if getattr(v, "__isabstractmethod__", False)}
    assert {"stream_text", "complete_json", "list_models", "health"} <= abstract
    for cls in (OllamaProvider, OpenAIProvider):
        assert not inspect.isabstract(cls)
        for name in ("stream_text", "complete_json"):
            assert list(inspect.signature(getattr(cls, name)).parameters)[1:] == list(
                inspect.signature(getattr(LLMProvider, name)).parameters)[1:], (cls, name)


def test_ai_settings_bounds():
    s = Settings()
    assert (s.ai.temperature, s.ai.timeout_s, s.ai.max_retries) == (0.4, 60, 2)
    for bad in ({"temperature": 3}, {"timeoutS": 1}, {"maxRetries": 9}):
        with pytest.raises(ValueError):
            Settings.model_validate({"ai": bad})


# ── temperature & model ─────────────────────────────────────────────────────

async def test_temperature_is_configurable_and_capped_for_structured_output(ctx):
    fake = FakeOllama(json_handler=lambda schema, msgs: {"ok": True})
    m, _ = manager(ctx, fake.transport(), temperature=0.9)
    await collect(m.stream(MSGS))
    assert fake.requests[-1]["body"]["options"]["temperature"] == 0.9
    await m.json(MSGS, schema={"type": "object"}, name="x")
    assert fake.requests[-1]["body"]["options"]["temperature"] == 0.3
    await collect(m.stream(MSGS, temperature=0.1))  # per-call override
    assert fake.requests[-1]["body"]["options"]["temperature"] == 0.1


async def test_openai_temperature_only_where_supported():
    bodies = []

    def handler(req):
        body = json.loads(req.read())
        bodies.append(body)
        if body["model"] == "picky" and "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported parameter: 'temperature'", "param": "temperature"}})
        return httpx.Response(200, content=openai_sse(["ok"]))

    t = httpx.MockTransport(handler)
    await collect(OpenAIProvider("sk", "gpt-4.1-mini", transport=t).stream_text(MSGS, temperature=0.7))
    assert bodies[-1]["temperature"] == 0.7
    await collect(OpenAIProvider("sk", "o3-mini", transport=t).stream_text(MSGS, temperature=0.7))
    assert "temperature" not in bodies[-1]
    assert not OpenAIProvider("sk", "gpt-5").supports_temperature()

    # A model that rejects it at runtime: retried once without, then remembered.
    _learned_no_temperature.discard("picky")
    p = OpenAIProvider("sk", "picky", transport=t)
    assert p.supports_temperature()
    n = len(bodies)
    assert await collect(p.stream_text(MSGS, temperature=0.7)) == "ok"
    assert len(bodies) == n + 2 and "temperature" not in bodies[-1]
    assert not p.supports_temperature()


# ── timeouts & retries ──────────────────────────────────────────────────────

async def test_timeouts_are_reported_and_retried(ctx):
    calls = []

    def handler(req):
        calls.append(1)
        raise httpx.ReadTimeout("slow", request=req)

    m, sleeps = manager(ctx, httpx.MockTransport(handler), timeout_s=15, max_retries=2)
    with pytest.raises(ProviderError) as e:
        await collect(m.stream(MSGS))
    assert e.value.kind == "timeout" and "15 s" in e.value.message and "gave up after 3 attempts" in e.value.message
    assert len(calls) == 3 and len(sleeps.delays) == 2 and sleeps.delays[1] > sleeps.delays[0]
    st = m.stats_dict("ollama")
    assert st["retries"] == 2 and st["errors"] == 1 and st["requests"] == 1


async def test_transient_errors_retry_then_succeed_and_honour_retry_after(ctx):
    fake = FakeOllama()
    script = [httpx.Response(503, json={"error": "loading"}), httpx.Response(429, headers={"retry-after": "3"}, json={"error": "busy"})]

    def handler(req):
        return script.pop(0) if script else fake(req)

    m, sleeps = manager(ctx, httpx.MockTransport(handler))
    r = StreamResult()
    assert await collect(m.stream(MSGS, result=r)) == fake.answer
    assert r.attempts == 3 and sleeps.delays[-1] >= 3
    assert m.stats_dict("ollama")["retries"] == 2 and m.stats_dict("ollama")["lastError"] is None


async def test_permanent_errors_are_not_retried(ctx):
    seen = []

    def handler(req):
        seen.append(1)
        return httpx.Response(429, json={"error": {"code": "insufficient_quota", "message": "no credit"}})

    m, sleeps = manager(ctx, httpx.MockTransport(handler), provider="openai")
    with pytest.raises(ProviderError) as e:
        await collect(m.stream(MSGS))
    assert e.value.kind == "rate_limit" and len(seen) == 1 and sleeps.delays == [] and "attempts" not in e.value.message


async def test_a_stream_is_not_retried_after_text_was_shown(ctx):
    calls = []

    async def body():
        yield b'{"message": {"content": "Half an "}, "done": false}\n'
        raise httpx.ReadError("connection reset")

    def handler(req):
        calls.append(1)
        return httpx.Response(200, content=body())

    m, _ = manager(ctx, httpx.MockTransport(handler))
    got = []
    with pytest.raises(ProviderError) as e:
        async for d in m.stream(MSGS):
            got.append(d)
    assert got == ["Half an "] and e.value.kind == "connection" and len(calls) == 1


async def test_malformed_json_is_retried(ctx):
    replies = ["not json", json.dumps({"ok": 1})]

    def handler(req):
        return httpx.Response(200, json={"message": {"content": replies.pop(0)}, "done": True})

    m, _ = manager(ctx, httpx.MockTransport(handler), max_retries=0)
    assert await m.json(MSGS, schema={"type": "object"}, name="x") == {"ok": 1}

    # …but with retries off, a connection failure isn't retried.
    calls = []

    def down(req):
        calls.append(1)
        raise httpx.ConnectError("refused", request=req)

    m, _ = manager(ctx, httpx.MockTransport(down), max_retries=0)
    with pytest.raises(ProviderError):
        await m.json(MSGS, schema={"type": "object"}, name="x")
    assert len(calls) == 1


# ── cancellation ────────────────────────────────────────────────────────────

class SlowStream:
    """Streams one delta, then waits forever; records when the response is closed."""

    def __init__(self):
        self.closed = asyncio.Event()
        self.started = asyncio.Event()

    async def body(self):
        try:
            yield b'{"message": {"content": "Thinking"}, "done": false}\n'
            self.started.set()
            await asyncio.sleep(3600)
        finally:
            self.closed.set()

    def handler(self, req):
        if req.url.path == "/api/chat" and json.loads(req.content).get("stream"):
            return httpx.Response(200, content=self.body())
        return httpx.Response(200, content=self.body())  # non-streaming JSON call hangs too


async def test_cancelling_a_stream_closes_the_connection(ctx):
    slow = SlowStream()
    m, _ = manager(ctx, httpx.MockTransport(slow.handler))
    task = asyncio.create_task(collect(m.stream(MSGS)))
    await asyncio.wait_for(slow.started.wait(), 2)
    assert m.inflight == 1
    assert m.cancel_all() == 1
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(slow.closed.wait(), 2)
    assert m.stats_dict("ollama")["cancelled"] == 1 and m.inflight == 0


async def test_cancel_all_turns_a_pending_json_request_into_a_cancelled_error(ctx):
    slow = SlowStream()
    m, _ = manager(ctx, httpx.MockTransport(slow.handler))
    task = asyncio.create_task(m.json(MSGS, schema={"type": "object"}, name="x"))
    await asyncio.sleep(0.05)
    assert m.cancel_all() == 1
    with pytest.raises(ProviderError) as e:
        await task
    assert e.value.kind == "cancelled"


def test_live_answer_can_be_stopped(client, ctx, fake_ollama):
    slow = SlowStream()
    ctx.llm.transport = httpx.MockTransport(slow.handler)
    client.post("/live/start", json={"sources": ["mic"]})
    client.post("/live/ask", json={"question": "What is a mutex?"})
    wait_for(lambda: client.get("/live/state").json()["answers"][-1]["text"] == "Thinking")
    assert client.post("/live/answer/cancel").json() == {"cancelled": True}
    wait_for(lambda: client.get("/live/state").json()["answers"][-1]["status"] == "cancelled")
    assert client.post("/live/answer/cancel").json() == {"cancelled": False}
    client.post("/live/stop")


# ── health & usage ──────────────────────────────────────────────────────────

async def test_health_reports_latency_model_and_failures(ctx):
    fake = FakeOllama()
    m, _ = manager(ctx, fake.transport())
    h = await m.health("ollama")
    assert h["ok"] and h["reachable"] and h["modelAvailable"] and h["version"] == "0.9.0"
    assert h["latencyMs"] >= 0 and h["supportsTemperature"] and h["error"] is None
    assert m.stats_dict("ollama")["lastHealth"]["ok"] is True
    assert not any(r["path"] == "/api/chat" for r in fake.requests)  # no interview content

    fake.down = True
    h = await m.health("ollama")
    assert not h["ok"] and not h["reachable"] and h["error"]["kind"] == "connection" and "ollama serve" in h["message"]

    o, _ = manager(ctx, httpx.MockTransport(lambda r: httpx.Response(401, json={})), provider="openai", openai_model="o3")
    h = await o.health("openai")
    assert h["error"]["kind"] == "auth" and h["reachable"] and h["supportsTemperature"] is False


async def test_usage_is_reported_for_streams_and_json(ctx):
    fake = FakeOllama(json_handler=lambda schema, msgs: {"ok": True})
    m, _ = manager(ctx, fake.transport())
    r = StreamResult()
    await collect(m.stream(MSGS, result=r))
    assert r.usage.input_tokens == 42 and r.model == "llama3.2:3b"
    jr = StreamResult()
    await m.json(MSGS, schema={"type": "object"}, name="x", result=jr)
    assert (jr.usage.input_tokens, jr.usage.output_tokens) == (30, 12)
    st = m.stats_dict("ollama")
    assert st["inputTokens"] == 72 and st["requests"] == 2


def test_health_and_cancel_endpoints(client):
    h = client.get("/providers/ollama/health").json()
    assert h["ok"] and "latencyMs" in h
    t = client.post("/providers/ollama/test").json()
    assert t["ok"] and t["stats"]["lastHealth"]["ok"]
    assert client.post("/ai/cancel").json() == {"cancelled": 0}
    prov = client.get("/providers").json()["providers"]
    assert all("supportsTemperature" in p for p in prov)


# ── answer guidelines & styles ──────────────────────────────────────────────

def test_answer_guidelines_and_styles():
    for phrase in ("conversational", "say aloud", "technically accurate", "not generic", "don't invent any", "[placeholder]"):
        assert phrase in ANSWER_GUIDELINES, phrase
    assert set(ANSWER_STYLES) == {"normal", "short", "detailed", "star", "technical", "example"}
    assert style_of("shorter") is ANSWER_STYLES["short"] and style_of("bogus") is ANSWER_STYLES["normal"]
    assert ANSWER_STYLES["short"].max_tokens < ANSWER_STYLES["normal"].max_tokens < ANSWER_STYLES["detailed"].max_tokens
    assert "Situation, Task, Action, Result" in ANSWER_STYLES["star"].instruction
    assert "never presented as their own experience" in ANSWER_STYLES["example"].instruction

    msgs = live_answer_messages("Tell me about a conflict you resolved.", [("interviewer", "Hi")], None, "star")
    assert ANSWER_STYLES["star"].instruction in msgs[0].content
    assert NO_RESUME in msgs[1].content  # with no context, it must not claim experience


@pytest.mark.parametrize("style", ["normal", "short", "detailed", "star", "technical", "example"])
def test_live_ask_accepts_every_style(client, fake_ollama, style):
    client.post("/live/start", json={"sources": ["mic"]})
    a = client.post("/live/ask", json={"question": "What is a mutex?", "style": style}).json()
    assert a["style"] == style
    wait_for(lambda: client.get("/live/state").json()["answers"][-1]["status"] == "done")
    chat = [r for r in fake_ollama.requests if r["path"] == "/api/chat"][-1]["body"]
    assert ANSWER_STYLES[style].instruction in chat["messages"][0]["content"]
    assert chat["options"]["num_predict"] == ANSWER_STYLES[style].max_tokens
    client.post("/live/stop")
    assert client.post("/live/ask", json={"question": "x", "style": "poem"}).status_code in (409, 422)
