"""Builds the configured provider and wraps every request with the same policy:

* **Consent:** interview content (and, separately, resume content) only goes
  to a cloud provider with the user's consent (`privacy.assert_may_send`).
* **Retries:** connection errors, timeouts, rate limits and 5xx responses are
  retried with exponential backoff and jitter, honouring `Retry-After`. A
  stream is only retried before its first delta, because text already shown
  can't be taken back. Malformed JSON is retried too.
* **Cancellation:** `cancel_all()` stops every in-flight request. Cancelling
  the consuming task works as well. Either way the HTTP connection is closed.
* **Stats and health:** per-provider request, error, retry and token counts,
  plus the last health check with its latency.
"""

from __future__ import annotations

import asyncio
import contextlib
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass, field

import httpx

from ..privacy import ConsentRequired, assert_may_send, is_cloud, may_send_resume
from ..secrets import SecretVault
from ..settings import SettingsRepo
from .base import LLMProvider, Message, ProviderError, RequestOptions, StreamResult
from .ollama_provider import OllamaProvider
from .openai_provider import OpenAIProvider

PROVIDERS = ("ollama", "openai")
BACKOFF_BASE_S = 0.5
BACKOFF_MAX_S = 8.0
JSON_TEMPERATURE_CAP = 0.3  # structured output (plans, scores) should be stable


@dataclass
class ProviderStats:
    requests: int = 0
    errors: int = 0
    retries: int = 0
    cancelled: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    last_latency_ms: int | None = None
    last_error: str | None = None
    last_request_at: float | None = None
    last_health: dict | None = field(default=None)


class ProviderManager:
    def __init__(self, settings: SettingsRepo, vault: SecretVault, transport: httpx.AsyncBaseTransport | None = None,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep):
        self.settings = settings
        self.vault = vault
        self.transport = transport
        self._sleep = sleep
        self.stats: dict[str, ProviderStats] = {pid: ProviderStats() for pid in PROVIDERS}
        self._inflight: set[asyncio.Task] = set()

    # ── building ────────────────────────────────────────────────────────────
    def build(self, provider_id: str | None = None) -> LLMProvider:
        s = self.settings.get()
        pid = provider_id or s.ai.provider
        opts = RequestOptions(timeout_s=float(s.ai.timeout_s))
        if pid == "ollama":
            return OllamaProvider(s.ai.ollama.base_url, s.ai.ollama.model, is_cloud=is_cloud(s, "ollama"),
                                  options=opts, transport=self.transport)
        if pid == "openai":
            return OpenAIProvider(self.vault.get("openai"), s.ai.openai.model, options=opts, transport=self.transport)
        raise ProviderError("config", f"Unknown provider '{pid}'")

    def resume_allowed(self, provider_id: str | None = None) -> bool:
        """May resume content go to the (active) provider right now?"""
        s = self.settings.get()
        return may_send_resume(s, provider_id or s.ai.provider)

    def for_content(self, provider_id: str | None = None, *, resume: bool = False) -> LLMProvider:
        """Provider for sending interview content. Enforces cloud (and resume) consent.

        Pass `resume=True` whenever the messages contain resume content.
        """
        p = self.build(provider_id)
        try:
            assert_may_send(self.settings.get(), p.id, resume=resume)
        except ConsentRequired as e:
            raise ProviderError("consent", str(e)) from None
        return p

    def _temperature(self, override: float | None, cap: float | None = None) -> float:
        t = self.settings.get().ai.temperature if override is None else override
        return min(t, cap) if cap is not None else t

    # ── retry policy ────────────────────────────────────────────────────────
    def _max_retries(self) -> int:
        return self.settings.get().ai.max_retries

    async def _backoff(self, pid: str, attempt: int, e: ProviderError) -> None:
        self.stats[pid].retries += 1
        delay = min(BACKOFF_MAX_S, BACKOFF_BASE_S * 2 ** (attempt - 1)) * (0.75 + random.random() * 0.5)
        if e.retry_after is not None:
            delay = min(BACKOFF_MAX_S * 4, max(delay, e.retry_after))
        await self._sleep(delay)

    @staticmethod
    def _gave_up(e: ProviderError, attempts: int) -> ProviderError:
        if attempts <= 1:
            return e
        return ProviderError(e.kind, f"{e.message} (gave up after {attempts} attempts)", retryable=False, retry_after=e.retry_after)

    # ── stats ───────────────────────────────────────────────────────────────
    def _record(self, pid: str, started: float, result: StreamResult | None = None, error: ProviderError | None = None) -> None:
        st = self.stats.setdefault(pid, ProviderStats())
        st.requests += 1
        st.last_request_at = time.time()
        st.last_latency_ms = int((time.monotonic() - started) * 1000)
        if result is not None:
            st.input_tokens += result.usage.input_tokens
            st.output_tokens += result.usage.output_tokens
        if error:
            st.errors += 1
            st.last_error = error.message
        else:
            st.last_error = None

    def stats_dict(self, pid: str) -> dict:
        d = asdict(self.stats.get(pid, ProviderStats()))
        return {
            "requests": d["requests"], "errors": d["errors"], "retries": d["retries"], "cancelled": d["cancelled"],
            "inputTokens": d["input_tokens"], "outputTokens": d["output_tokens"],
            "lastLatencyMs": d["last_latency_ms"], "lastError": d["last_error"], "lastRequestAt": d["last_request_at"],
            "lastHealth": d["last_health"],
        }

    # ── cancellation ────────────────────────────────────────────────────────
    @contextlib.contextmanager
    def _track(self):
        task = asyncio.current_task()
        if task is not None:
            self._inflight.add(task)
        try:
            yield
        finally:
            if task is not None:
                self._inflight.discard(task)

    def cancel_all(self) -> int:
        """Cancel every in-flight AI request. Returns how many were cancelled."""
        n = 0
        for t in list(self._inflight):
            if not t.done():
                t.cancel()
                n += 1
        return n

    @property
    def inflight(self) -> int:
        return sum(1 for t in self._inflight if not t.done())

    # ── requests ────────────────────────────────────────────────────────────
    async def stream(
        self, messages: list[Message], *, max_tokens: int = 600, provider_id: str | None = None,
        result: StreamResult | None = None, resume: bool = False, temperature: float | None = None,
    ) -> AsyncIterator[str]:
        """Stream text from the active provider (the consuming task is cancellable)."""
        p = self.for_content(provider_id, resume=resume)
        result = result if result is not None else StreamResult()
        result.model = p.model
        temp = self._temperature(temperature)
        retries = self._max_retries()
        started = time.monotonic()
        attempt = 0
        with self._track():
            while True:
                attempt += 1
                result.attempts = attempt
                emitted = False
                try:
                    async for d in p.stream_text(messages, max_tokens=max_tokens, temperature=temp, result=result):
                        emitted = True
                        yield d
                    self._record(p.id, started, result)
                    return
                except ProviderError as e:
                    if emitted or not e.retryable or attempt > retries:
                        err = self._gave_up(e, attempt)
                        self._record(p.id, started, result, error=err)
                        raise err from None
                    await self._backoff(p.id, attempt, e)
                except asyncio.CancelledError:
                    self.stats[p.id].cancelled += 1
                    raise

    async def json(
        self, messages: list[Message], *, schema: dict, name: str, max_tokens: int = 1500, provider_id: str | None = None,
        resume: bool = False, temperature: float | None = None, result: StreamResult | None = None,
    ) -> dict:
        """One structured response. `cancel_all()` turns into ProviderError('cancelled')."""
        p = self.for_content(provider_id, resume=resume)
        result = result if result is not None else StreamResult()
        temp = self._temperature(temperature, cap=JSON_TEMPERATURE_CAP)
        retries = self._max_retries()
        started = time.monotonic()
        attempt = 0
        while True:
            attempt += 1
            result.attempts = attempt
            # Run the call as its own task so cancel_all() can stop it without
            # cancelling the HTTP handler that awaits us.
            inner = asyncio.ensure_future(p.complete_json(messages, schema=schema, name=name, max_tokens=max_tokens,
                                                          temperature=temp, result=result))
            self._inflight.add(inner)
            try:
                out = await inner
                self._record(p.id, started, result)
                return out
            except ProviderError as e:
                # Malformed JSON always gets one more try, even with retries set to 0.
                limit = max(1, retries) if e.kind == "bad_response" else retries
                if not e.retryable or attempt > limit:
                    err = self._gave_up(e, attempt)
                    self._record(p.id, started, result, error=err)
                    raise err from None
                await self._backoff(p.id, attempt, e)
            except asyncio.CancelledError:
                self.stats[p.id].cancelled += 1
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    inner.cancel()
                    raise  # our caller was cancelled
                raise ProviderError("cancelled", "Request cancelled.") from None
            finally:
                self._inflight.discard(inner)

    # ── health ──────────────────────────────────────────────────────────────
    async def health(self, provider_id: str | None = None) -> dict:
        """Connectivity check that never sends interview content."""
        p = self.build(provider_id)
        t0 = time.monotonic()
        try:
            info = await p.health()
            info["reachable"] = True
            info["error"] = None
        except ProviderError as e:
            info = {"ok": False, "reachable": e.kind not in ("connection", "timeout"), "models": [], "modelAvailable": False,
                    "message": e.message, "error": e.to_dict()}
        info.update(provider=p.id, model=p.model, isCloud=p.is_cloud, supportsTemperature=p.supports_temperature(),
                    latencyMs=int((time.monotonic() - t0) * 1000), checkedAt=time.time())
        self.stats.setdefault(p.id, ProviderStats()).last_health = {k: v for k, v in info.items() if k != "models"}
        return info
