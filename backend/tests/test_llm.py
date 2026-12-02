import httpx
import pytest

from app.ai import Message, ProviderError, ProviderManager
from app.ai.base import StreamResult, parse_json_object
from app.ai.ollama_provider import OllamaProvider
from app.ai.openai_provider import OpenAIProvider
from app.secrets import SecretVault
from app.settings import SettingsRepo

from .fakes import FakeOllama, openai_sse

MSGS = [Message("system", "be brief"), Message("user", "hello")]


async def collect(agen):
    return "".join([d async for d in agen])


async def test_ollama_streaming_usage_and_models():
    fake = FakeOllama(answer="Hello there friend")
    p = OllamaProvider("http://127.0.0.1:11434", "llama3.2:3b", transport=fake.transport())
    r = StreamResult()
    assert await collect(p.stream_text(MSGS, result=r)) == "Hello there friend"
    assert (r.usage.input_tokens, r.usage.output_tokens) == (42, 3)
    body = fake.requests[-1]["body"]
    assert body["stream"] is True and body["messages"][0] == {"role": "system", "content": "be brief"}
    assert await p.list_models() == ["llama3.2:3b"]
    assert (await p.health())["ok"] is True


async def test_ollama_errors_are_actionable():
    fake = FakeOllama()
    p = OllamaProvider("http://127.0.0.1:11434", "missing-model", transport=fake.transport())
    with pytest.raises(ProviderError) as e:
        await collect(p.stream_text(MSGS))
    assert e.value.kind == "model" and "ollama pull missing-model" in e.value.message
    fake.down = True
    with pytest.raises(ProviderError) as e:
        await p.list_models()
    assert e.value.kind == "connection" and "ollama serve" in e.value.message
    with pytest.raises(ProviderError) as e:
        await collect(OllamaProvider("http://x", "", transport=fake.transport()).stream_text(MSGS))
    assert e.value.kind == "config"


async def test_openai_responses_api_streaming():
    seen = {}

    def handler(req: httpx.Request):
        seen["auth"] = req.headers.get("authorization")
        seen["body"] = req.read()
        return httpx.Response(200, content=openai_sse(["Hi", " there"]), headers={"content-type": "text/event-stream"})

    p = OpenAIProvider("sk-test", "gpt-test", transport=httpx.MockTransport(handler))
    r = StreamResult()
    assert await collect(p.stream_text(MSGS, max_tokens=50, result=r)) == "Hi there"
    import json
    body = json.loads(seen["body"])
    assert seen["auth"] == "Bearer sk-test"
    assert body["instructions"] == "be brief" and body["input"] == [{"role": "user", "content": "hello"}]
    assert body["stream"] is True and body["max_output_tokens"] == 50
    assert (r.usage.input_tokens, r.usage.output_tokens, r.model) == (10, 5, "gpt-test")


async def test_openai_structured_json_and_errors():
    import json

    def handler(req: httpx.Request):
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-test"}]})
        body = json.loads(req.read())
        assert body["text"]["format"]["type"] == "json_schema" and body["text"]["format"]["strict"] is True
        return httpx.Response(200, json={"output": [{"type": "reasoning"}, {"type": "message", "content": [{"type": "output_text", "text": '{"a": 1}'}]}]})

    p = OpenAIProvider("sk", "gpt-test", transport=httpx.MockTransport(handler))
    assert await p.complete_json(MSGS, schema={"type": "object"}, name="x") == {"a": 1}
    assert (await p.health())["ok"]

    def quota(req):
        return httpx.Response(429, json={"error": {"code": "insufficient_quota", "message": "quota"}})

    with pytest.raises(ProviderError) as e:
        await collect(OpenAIProvider("sk", "m", transport=httpx.MockTransport(quota)).stream_text(MSGS))
    assert e.value.kind == "rate_limit" and "ChatGPT subscription" in e.value.message
    with pytest.raises(ProviderError) as e:
        await collect(OpenAIProvider("sk", "m", transport=httpx.MockTransport(lambda r: httpx.Response(401, json={}))).stream_text(MSGS))
    assert e.value.kind == "auth"
    with pytest.raises(ProviderError) as e:
        await collect(OpenAIProvider(None, "m").stream_text(MSGS))
    assert e.value.kind == "auth"


def test_parse_json_tolerates_fences():
    assert parse_json_object('```json\n{"x": 2}\n```') == {"x": 2}
    assert parse_json_object('Sure! {"x": 3} hope that helps') == {"x": 3}
    with pytest.raises(ProviderError):
        parse_json_object("no json here")


async def test_hub_enforces_consent_and_tracks_stats(ctx):
    fake = FakeOllama()
    hub = ProviderManager(SettingsRepo(ctx.db), SecretVault(), transport=fake.transport())
    s = hub.settings.get()
    s.ai.ollama.model = "llama3.2:3b"
    hub.settings.save(s)
    assert await collect(hub.stream(MSGS)) == fake.answer
    st = hub.stats_dict("ollama")
    assert st["requests"] == 1 and st["outputTokens"] > 0 and st["lastError"] is None

    s.ai.provider = "openai"
    hub.settings.save(s)
    with pytest.raises(ProviderError) as e:
        await collect(hub.stream(MSGS))
    assert e.value.kind == "consent"
    s.ai.provider = "ollama"
    s.ai.ollama.base_url = "http://10.1.2.3:11434"  # remote Ollama is off-device too
    hub.settings.save(s)
    with pytest.raises(ProviderError) as e:
        await collect(hub.stream(MSGS))
    assert e.value.kind == "consent"
    assert len(fake.requests) == 1  # nothing was sent without consent
