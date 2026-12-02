"""OpenAI Responses API — https://platform.openai.com/docs/api-reference/responses

Plain HTTP (httpx) so the wire format is explicit and testable.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator

import httpx

from .base import LLMProvider, Message, ProviderError, StreamResult, parse_json_object, retry_after_seconds
from .streaming import iter_sse

API = "https://api.openai.com/v1"

# Reasoning models reject `temperature`. Anything else that rejects it is
# learned at runtime (see `_send`) and remembered for this process.
_NO_TEMPERATURE = re.compile(r"^(o\d|gpt-5(?!-chat))", re.IGNORECASE)
_learned_no_temperature: set[str] = set()


def model_supports_temperature(model: str) -> bool:
    return not (_NO_TEMPERATURE.match(model or "") or model in _learned_no_temperature)


class _TemperatureRejected(Exception):
    pass


def _split(messages: list[Message]) -> tuple[str, list[dict]]:
    instructions = "\n\n".join(m.content for m in messages if m.role == "system")
    items = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
    return instructions, items


def _usage(resp: dict, result: StreamResult | None, model: str) -> None:
    if result is not None:
        u = resp.get("usage") or {}
        result.usage.input_tokens = u.get("input_tokens", 0) or 0
        result.usage.output_tokens = u.get("output_tokens", 0) or 0
        result.model = resp.get("model") or model


class OpenAIProvider(LLMProvider):
    id = "openai"
    label = "OpenAI"
    is_cloud = True

    def __init__(self, api_key: str | None, model: str, *, base_url: str = API, **kw):
        super().__init__(model, **kw)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    def supports_temperature(self) -> bool:
        return model_supports_temperature(self.model)

    def _headers(self) -> dict:
        if not self.api_key:
            raise ProviderError("auth", "Add your OpenAI API key in AI Providers.")
        return {"Authorization": f"Bearer {self.api_key}"}

    def _unreachable(self, e: Exception) -> ProviderError:
        return ProviderError("connection", f"Can't reach OpenAI ({type(e).__name__}). Check your internet connection.", retryable=True)

    async def _raise_for(self, r: httpx.Response) -> None:
        if r.status_code < 400:
            return
        try:
            err = json.loads(await r.aread()).get("error") or {}
        except Exception:
            err = {}
        msg, code, param = err.get("message") or r.reason_phrase, err.get("code") or "", err.get("param") or ""
        if r.status_code == 400 and (param == "temperature" or "temperature" in str(msg).lower()):
            raise _TemperatureRejected()
        if r.status_code == 401:
            raise ProviderError("auth", "OpenAI rejected the API key. Check it in AI Providers.")
        if r.status_code == 429:
            if code == "insufficient_quota":
                raise ProviderError(
                    "rate_limit",
                    "Your OpenAI account has no API credit. API usage is billed separately from a ChatGPT subscription.",
                )
            raise ProviderError("rate_limit", "OpenAI rate limit reached. Try again in a moment.",
                                retryable=True, retry_after=retry_after_seconds(r))
        if r.status_code == 404 or code == "model_not_found":
            raise ProviderError("model", f"OpenAI model '{self.model}' isn't available to this API key.")
        raise ProviderError("server", f"OpenAI error {r.status_code}: {msg}", retryable=r.status_code >= 500)

    def _body(self, messages: list[Message], max_tokens: int, temperature: float | None, **extra) -> dict:
        instructions, items = _split(messages)
        body = {"model": self.model, "instructions": instructions, "input": items, "max_output_tokens": max_tokens, **extra}
        if temperature is not None and self.supports_temperature():
            body["temperature"] = temperature
        return body

    def _forget_temperature(self) -> None:
        _learned_no_temperature.add(self.model)

    async def stream_text(self, messages, *, max_tokens=600, temperature=None, result: StreamResult | None = None) -> AsyncIterator[str]:
        self._require_model()
        for _ in range(2):  # second pass only if the model rejected `temperature`
            body = self._body(messages, max_tokens, temperature, stream=True)
            try:
                async with self._client() as c, c.stream("POST", f"{self.base_url}/responses", json=body, headers=self._headers()) as r:
                    await self._raise_for(r)
                    async for evt in iter_sse(r):
                        t = evt.get("type")
                        if t == "response.output_text.delta":
                            if evt.get("delta"):
                                yield evt["delta"]
                        elif t == "response.completed":
                            _usage(evt.get("response") or {}, result, self.model)
                        elif t in ("response.failed", "error"):
                            err = (evt.get("response") or {}).get("error") or evt.get("error") or evt
                            raise ProviderError("server", f"OpenAI: {err.get('message', 'request failed')}")
                return
            except _TemperatureRejected:
                if "temperature" not in body:
                    raise ProviderError("server", "OpenAI rejected the request parameters.") from None
                self._forget_temperature()
            except httpx.TransportError as e:
                raise self._transport_error(e) from e

    async def complete_json(self, messages, *, schema, name, max_tokens=1500, temperature=None, result=None) -> dict:
        self._require_model()
        fmt = {"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}}
        resp: dict = {}
        for _ in range(2):
            body = self._body(messages, max_tokens, temperature, text=fmt)
            try:
                async with self._client() as c:
                    r = await c.post(f"{self.base_url}/responses", json=body, headers=self._headers())
                    await self._raise_for(r)
                    resp = r.json()
                break
            except _TemperatureRejected:
                if "temperature" not in body:
                    raise ProviderError("server", "OpenAI rejected the request parameters.") from None
                self._forget_temperature()
            except httpx.TransportError as e:
                raise self._transport_error(e) from e
        _usage(resp, result, self.model)
        text = "".join(
            part.get("text", "")
            for item in resp.get("output", [])
            if item.get("type") == "message"
            for part in item.get("content", [])
            if part.get("type") == "output_text"
        )
        if not text:
            raise ProviderError("bad_response", "OpenAI returned an empty response.", retryable=True)
        return parse_json_object(text)

    async def list_models(self) -> list[str]:
        try:
            async with self._client() as c:
                r = await c.get(f"{self.base_url}/models", headers=self._headers())
                await self._raise_for(r)
                return sorted(m["id"] for m in r.json().get("data", []))
        except httpx.TransportError as e:
            raise self._transport_error(e) from e

    async def health(self) -> dict:
        models = await self.list_models()
        available = bool(self.model) and self.model in models
        if not self.model:
            msg = "API key works. Choose a model."
        elif available:
            msg = "API key works"
        else:
            msg = f"API key works, but '{self.model}' isn't available to it."
        return {"ok": available, "models": models, "modelAvailable": available, "message": msg}
