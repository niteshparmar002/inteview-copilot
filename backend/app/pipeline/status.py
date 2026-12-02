"""Pipeline status: one event type per stage, plus a snapshot for late joiners.

Events (all carry `stage` and `at`):

    pipeline.capturing     {sources: {mic, system}}           audio frames arriving or stopping
    pipeline.transcribing  {active, pending, queue, source?}  speech being transcribed (on change)
    pipeline.detecting     {state: waiting|done, text, isQuestion?, questionId?}
    pipeline.generating    {answerId, questionId, provider, model, style}
    pipeline.completed     {answerId, latencyMs, firstTokenMs, usage}
    pipeline.error         {where: capture|transcription|queue|answer, message, kind?}

`snapshot()["stage"]` is the most advanced activity happening right now.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

STAGES = ("capturing", "transcribing", "detecting", "generating", "completed", "error")
Publish = Callable[[str, Any], Awaitable[None]]


class PipelineStatus:
    def __init__(self, publish: Publish):
        self._publish = publish
        self.reset()

    def reset(self) -> None:
        self.capturing: dict[str, bool] = {"mic": False, "system": False}
        self.transcribing = {"active": False, "pending": 0, "queue": 0}
        self.detecting: dict = {"state": "idle"}
        self.generating: dict | None = None
        self.completed: dict | None = None
        self.last_error: dict | None = None
        self.dropped = {"frames": 0, "partials": 0, "finals": 0, "duplicates": 0, "echoes": 0}

    # ── emit ────────────────────────────────────────────────────────────────
    def _emit(self, stage: str, data: dict) -> None:
        payload = {**data, "stage": stage, "at": time.time()}
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return  # no loop (sync tests / shutdown): the snapshot still updates
        loop.create_task(self._publish(f"pipeline.{stage}", payload))

    def set_capturing(self, source: str, on: bool) -> None:
        if self.capturing.get(source) == on:
            return
        self.capturing[source] = on
        self._emit("capturing", {"sources": dict(self.capturing)})

    def set_transcribing(self, pending: int, queue: int, source: str | None = None) -> None:
        active = pending > 0
        changed = active != self.transcribing["active"]
        self.transcribing = {"active": active, "pending": pending, "queue": queue}
        if changed:
            self._emit("transcribing", {**self.transcribing, "source": source})

    def detecting_waiting(self, text: str) -> None:
        first = self.detecting.get("state") != "waiting"
        self.detecting = {"state": "waiting", "text": text}
        if first:
            self._emit("detecting", dict(self.detecting))

    def detecting_done(self, text: str, is_question: bool, question_id: int) -> None:
        self.detecting = {"state": "done", "text": text, "isQuestion": is_question, "questionId": question_id}
        self._emit("detecting", dict(self.detecting))

    def generating_started(self, answer: dict) -> None:
        self.generating = {k: answer.get(k) for k in ("id", "questionId", "provider", "model", "style")}
        self.generating["answerId"] = self.generating.pop("id")
        self._emit("generating", dict(self.generating))

    def generating_finished(self, answer: dict, status: str) -> None:
        if self.generating and self.generating.get("answerId") == answer.get("id"):
            self.generating = None
        if status == "done":
            self.completed = {"answerId": answer["id"], "latencyMs": answer.get("latencyMs"),
                              "firstTokenMs": answer.get("firstTokenMs"), "usage": answer.get("usage")}
            self._emit("completed", dict(self.completed))

    def error(self, where: str, message: str, kind: str | None = None) -> None:
        self.last_error = {"where": where, "message": message, "kind": kind, "at": time.time()}
        self._emit("error", {"where": where, "message": message, "kind": kind})

    def count_drop(self, what: str, n: int = 1) -> None:
        self.dropped[what] = self.dropped.get(what, 0) + n

    # ── snapshot ────────────────────────────────────────────────────────────
    def stage(self) -> str:
        if self.generating:
            return "generating"
        if self.detecting.get("state") == "waiting":
            return "detecting"
        if self.transcribing["active"]:
            return "transcribing"
        if any(self.capturing.values()):
            return "capturing"
        return "idle"

    def snapshot(self) -> dict:
        return {
            "stage": self.stage(),
            "capturing": dict(self.capturing),
            "transcribing": dict(self.transcribing),
            "detecting": dict(self.detecting),
            "generating": dict(self.generating) if self.generating else None,
            "completed": dict(self.completed) if self.completed else None,
            "lastError": dict(self.last_error) if self.last_error else None,
            "dropped": dict(self.dropped),
        }
