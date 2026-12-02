"""Streaming helpers shared by the providers.

* `StreamResult` collects metadata (usage, model, attempts) while text streams.
* `iter_sse` / `iter_ndjson` turn an httpx streaming response into JSON events.

Cancellation needs no special code here: cancelling the task that iterates a
provider stream raises `CancelledError` inside the `async with` blocks, which
closes the HTTP response and its connection.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens

    def to_dict(self) -> dict:
        return {"inputTokens": self.input_tokens, "outputTokens": self.output_tokens}


@dataclass
class StreamResult:
    """Filled in while / after a request (streaming or not)."""

    usage: Usage = field(default_factory=Usage)
    model: str = ""
    attempts: int = 0  # set by the manager: 1 = no retries were needed


async def iter_sse(response: httpx.Response) -> AsyncIterator[dict]:
    """Server-sent events → parsed JSON payloads (`data:` lines only)."""
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            evt = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(evt, dict):
            yield evt


async def iter_ndjson(response: httpx.Response) -> AsyncIterator[dict]:
    """Newline-delimited JSON (Ollama) → parsed objects."""
    async for line in response.aiter_lines():
        if not line.strip():
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(evt, dict):
            yield evt
