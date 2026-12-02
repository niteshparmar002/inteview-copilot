"""The provider interface every AI backend implements, plus shared types.

Providers do one HTTP request per call and translate failures into
`ProviderError` with an actionable message and a `retryable` flag. Retries,
consent, cancellation bookkeeping and statistics live in `manager.py`, so
they behave the same for every provider.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Literal

import httpx

from .streaming import StreamResult, Usage

__all__ = ["ErrorKind", "LLMProvider", "Message", "ProviderError", "RequestOptions", "StreamResult", "Usage",
           "parse_json_object", "retry_after_seconds"]

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


ErrorKind = Literal[
    "config", "consent", "auth", "connection", "timeout", "model", "rate_limit", "bad_response", "server", "cancelled",
]


class ProviderError(Exception):
    def __init__(self, kind: ErrorKind, message: str, *, retryable: bool = False, retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retryable = retryable
        self.retry_after = retry_after

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message}


@dataclass(frozen=True)
class RequestOptions:
    """Per-request knobs, taken from AI Providers."""

    timeout_s: float = 60.0  # max wait for the connection or for the next bytes of a response
    connect_timeout_s: float = 10.0

    def httpx_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(self.timeout_s, connect=min(self.connect_timeout_s, self.timeout_s))


def retry_after_seconds(r: httpx.Response) -> float | None:
    v = r.headers.get("retry-after")
    if not v:
        return None
    try:
        return max(0.0, float(v))
    except ValueError:
        try:
            from datetime import UTC, datetime

            return max(0.0, (parsedate_to_datetime(v) - datetime.now(UTC)).total_seconds())
        except Exception:
            return None


class LLMProvider(ABC):
    """Common interface for Ollama, OpenAI and any future provider."""

    id: str
    label: str
    is_cloud: bool

    def __init__(self, model: str, *, options: RequestOptions | None = None, transport: httpx.AsyncBaseTransport | None = None):
        self.model = model
        self.options = options or RequestOptions()
        self._transport = transport

    # ── shared plumbing ─────────────────────────────────────────────────────
    def _client(self, **kw) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=self._transport, timeout=self.options.httpx_timeout(), **kw)

    def _require_model(self) -> None:
        if not self.model:
            raise ProviderError("config", f"Choose a {self.label} model in AI Providers.")

    def _transport_error(self, e: httpx.TransportError) -> ProviderError:
        if isinstance(e, httpx.TimeoutException):
            what = "connect" if isinstance(e, httpx.ConnectTimeout) else "respond"
            return ProviderError(
                "timeout",
                f"{self.label} didn't {what} within {self.options.timeout_s:g} s. "
                "It may be busy or loading the model. Try again, or raise the timeout in AI Providers.",
                retryable=True,
            )
        return self._unreachable(e)

    @abstractmethod
    def _unreachable(self, e: Exception) -> ProviderError: ...

    def supports_temperature(self) -> bool:
        return True

    # ── interface ───────────────────────────────────────────────────────────
    @abstractmethod
    def stream_text(
        self, messages: list[Message], *, max_tokens: int = 600, temperature: float | None = None,
        result: StreamResult | None = None,
    ) -> AsyncIterator[str]:
        """Yield text deltas. Fills `result.usage` / `result.model` when the provider reports them."""

    @abstractmethod
    async def complete_json(
        self, messages: list[Message], *, schema: dict, name: str, max_tokens: int = 1500,
        temperature: float | None = None, result: StreamResult | None = None,
    ) -> dict:
        """Return one JSON object matching `schema`."""

    @abstractmethod
    async def list_models(self) -> list[str]: ...

    @abstractmethod
    async def health(self) -> dict:
        """Connectivity check that sends no interview content.

        Returns {ok, message, models, modelAvailable, version?}; raises ProviderError when unreachable.
        """


def parse_json_object(text: str) -> dict:
    """Parse a JSON object, tolerating code fences or leading prose."""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{") :] if "{" in t else t
    try:
        v = json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start < 0 or end <= start:
            raise ProviderError("bad_response", "The model did not return valid JSON.", retryable=True) from None
        try:
            v = json.loads(t[start : end + 1])
        except json.JSONDecodeError:
            raise ProviderError("bad_response", "The model did not return valid JSON.", retryable=True) from None
    if not isinstance(v, dict):
        raise ProviderError("bad_response", "The model returned JSON that isn't an object.", retryable=True)
    return v
