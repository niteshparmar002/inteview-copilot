"""Ollama (local or self-hosted) — https://github.com/ollama/ollama/blob/main/docs/api.md"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx

from .base import LLMProvider, Message, ProviderError, StreamResult, parse_json_object, retry_after_seconds
from .streaming import iter_ndjson


def _wire(messages: list[Message]) -> list[dict]:
    return [{"role": m.role, "content": m.content} for m in messages]


class OllamaProvider(LLMProvider):
    id = "ollama"
    label = "Ollama"

    def __init__(self, base_url: str, model: str, *, is_cloud: bool = False, **kw):
        super().__init__(model, **kw)
        self.base_url = base_url.rstrip("/")
        self.is_cloud = is_cloud

    def _unreachable(self, e: Exception) -> ProviderError:
        return ProviderError(
            "connection",
            f"Can't reach Ollama at {self.base_url}. Is it running? Start it with `ollama serve`. ({type(e).__name__})",
            retryable=True,
        )

    async def _raise_for(self, r: httpx.Response) -> None:
        if r.status_code < 400:
            return
        try:
            msg = json.loads(await r.aread()).get("error", "")
        except Exception:
            msg = ""
        if r.status_code == 404 or "not found" in msg:
            raise ProviderError("model", f"Ollama model '{self.model}' isn't installed. Run `ollama pull {self.model}`.")
        if r.status_code == 429:
            raise ProviderError("rate_limit", "Ollama is busy with other requests. Try again in a moment.",
                                retryable=True, retry_after=retry_after_seconds(r))
        raise ProviderError("server", f"Ollama error {r.status_code}: {msg or r.reason_phrase}", retryable=r.status_code >= 500)

    def _options(self, max_tokens: int, temperature: float | None) -> dict:
        opts: dict = {"num_predict": max_tokens}
        if temperature is not None:
            opts["temperature"] = temperature
        return opts

    @staticmethod
    def _usage(evt: dict, result: StreamResult | None, model: str) -> None:
        if result is not None:
            result.usage.input_tokens = evt.get("prompt_eval_count", 0) or 0
            result.usage.output_tokens = evt.get("eval_count", 0) or 0
            result.model = evt.get("model") or model

    async def stream_text(self, messages, *, max_tokens=600, temperature=None, result: StreamResult | None = None) -> AsyncIterator[str]:
        self._require_model()
        body = {"model": self.model, "messages": _wire(messages), "stream": True, "options": self._options(max_tokens, temperature)}
        try:
            async with self._client() as c, c.stream("POST", f"{self.base_url}/api/chat", json=body) as r:
                await self._raise_for(r)
                async for evt in iter_ndjson(r):
                    if evt.get("error"):
                        raise ProviderError("server", f"Ollama: {evt['error']}")
                    delta = (evt.get("message") or {}).get("content") or ""
                    if delta:
                        yield delta
                    if evt.get("done"):
                        self._usage(evt, result, self.model)
        except httpx.TransportError as e:
            raise self._transport_error(e) from e

    async def complete_json(self, messages, *, schema, name, max_tokens=1500, temperature=None, result=None) -> dict:
        self._require_model()
        body = {
            "model": self.model,
            "messages": _wire(messages),
            "stream": False,
            "format": schema,  # Ollama structured outputs (JSON schema)
            "options": self._options(max_tokens, temperature),
        }
        try:
            async with self._client() as c:
                r = await c.post(f"{self.base_url}/api/chat", json=body)
                await self._raise_for(r)
                data = r.json()
        except httpx.TransportError as e:
            raise self._transport_error(e) from e
        self._usage(data, result, self.model)
        return parse_json_object((data.get("message") or {}).get("content", ""))

    async def list_models(self) -> list[str]:
        try:
            async with self._client() as c:
                r = await c.get(f"{self.base_url}/api/tags")
                await self._raise_for(r)
                return sorted(m["name"] for m in r.json().get("models", []))
        except httpx.TransportError as e:
            raise self._transport_error(e) from e

    async def health(self) -> dict:
        try:
            async with self._client() as c:
                r = await c.get(f"{self.base_url}/api/version")
                await self._raise_for(r)
                version = r.json().get("version")
        except httpx.TransportError as e:
            raise self._transport_error(e) from e
        models = await self.list_models()
        available = bool(self.model) and (self.model in models or f"{self.model}:latest" in models)
        if not self.model:
            msg = "Connected. Choose a model."
        elif available:
            msg = "Connected"
        else:
            msg = f"Connected, but '{self.model}' isn't installed (ollama pull {self.model})."
        return {"ok": available, "version": version, "models": models, "modelAvailable": available, "message": msg}
