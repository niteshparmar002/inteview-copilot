"""WebSocket fan-out for real-time events.

Each client has its own bounded send queue drained by its own writer task,
so a slow or stalled window never blocks the pipeline or the other clients.
On overflow, low-value events that a newer event supersedes (captions,
levels, status snapshots) are dropped first. If the queue is still full of
events that can't be lost (answer text, finals), the client is disconnected.
It reconnects and resyncs from `/live/state`, which is better than silently
showing a corrupted answer.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from typing import Any

from fastapi import WebSocket

log = logging.getLogger(__name__)

CLIENT_QUEUE = 512
# Superseded by the next event of the same kind, so safe to drop under pressure.
DROPPABLE = ("transcript.partial", "pipeline.", "stt.status", "audio.")


def droppable(type_: str) -> bool:
    return type_.startswith(DROPPABLE)


class _Client:
    def __init__(self, ws: WebSocket, maxsize: int):
        self.ws = ws
        self.maxsize = maxsize
        self.queue: deque[dict] = deque()
        self.wake = asyncio.Event()
        self.dropped = 0
        self.task: asyncio.Task | None = None
        self.closed = False

    def offer(self, msg: dict) -> bool:
        """Queue a message. Returns False if the client must be disconnected."""
        if len(self.queue) >= self.maxsize:
            victim = next((m for m in self.queue if droppable(m["type"])), None)
            if victim is not None:
                self.queue.remove(victim)
                self.dropped += 1
            elif droppable(msg["type"]):
                self.dropped += 1
                return True  # drop the new low-value message instead
            else:
                return False
        self.queue.append(msg)
        self.wake.set()
        return True

    async def run(self, on_dead) -> None:
        try:
            while not self.closed:
                await self.wake.wait()
                self.wake.clear()
                while self.queue:
                    await self.ws.send_json(self.queue.popleft())
        except Exception:
            pass
        finally:
            await on_dead(self)


class EventHub:
    def __init__(self, client_queue: int = CLIENT_QUEUE) -> None:
        self._clients: dict[WebSocket, _Client] = {}
        self._client_queue = client_queue
        self.dropped = 0
        self.disconnected_slow = 0

    async def add(self, ws: WebSocket) -> None:
        c = _Client(ws, self._client_queue)
        self._clients[ws] = c
        c.task = asyncio.create_task(c.run(self._dead))

    async def _dead(self, c: _Client) -> None:
        self._clients.pop(c.ws, None)

    async def remove(self, ws: WebSocket) -> None:
        c = self._clients.pop(ws, None)
        if c:
            c.closed = True
            c.wake.set()
            if c.task and c.task is not asyncio.current_task():
                c.task.cancel()

    def send(self, ws: WebSocket, type_: str, data: Any = None) -> None:
        """Queue a message for one client (keeps all writes on its writer task)."""
        c = self._clients.get(ws)
        if c:
            c.offer({"type": type_, "data": data})

    @property
    def count(self) -> int:
        return len(self._clients)

    async def publish(self, type_: str, data: Any = None) -> None:
        """Never blocks on a client: it only enqueues."""
        msg = {"type": type_, "data": data}
        for ws, c in list(self._clients.items()):
            before = c.dropped
            if not c.offer(msg):
                log.warning("event client too slow; disconnecting it so it can resync")
                self.disconnected_slow += 1
                await self.remove(ws)
                with contextlib.suppress(Exception):
                    await ws.close(code=1013)  # try again later
                continue
            self.dropped += c.dropped - before

    def stats(self) -> dict:
        return {"clients": self.count, "dropped": self.dropped, "disconnectedSlow": self.disconnected_slow}
