"""Mode A — live interview assistant.

transcript.final → TranscriptStore (ordered, de-duplicated, mic echo removed)
→ interviewer TurnBuffer → pause ≥ TURN_GAP → question detection → context
(resume, job description, recent transcript) → streamed answer from the
selected provider → `answer.*` events (main window + floating window).

* A newer question cancels the answer still being generated for an older one.
* The same question never gets two answers: a repeat (the interviewer asks
  again, "Answer this" on an answered line, a double submit) reuses the
  existing answer. Only an explicit regenerate makes a new one.
* Every stage reports through `PipelineStatus` (`pipeline.*` events).
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Literal

from pydantic import Field

from .contexts import ContextRepo
from .db import Database
from .ai import ProviderError, ProviderManager
from .ai import StreamResult
from .ai.prompts import StyleName, live_answer_messages, style_of
from .resume.render import resume_for_prompt
from .pipeline.status import PipelineStatus
from .pipeline.transcript_store import Segment, TranscriptStore, similarity
from .question import TurnBuffer, detect
from .settings import Model, SettingsRepo
from .stt.service import TranscriptionService

log = logging.getLogger(__name__)

TURN_GAP_S = 0.9  # interviewer silence that ends a turn
DELTA_FLUSH_S = 0.06
SAME_QUESTION = 0.9  # word similarity above which two questions count as the same
REUSE_WINDOW_S = 120  # …when asked within this long of each other
REGENERATE_DEBOUNCE_S = 1.0
Style = StyleName


class LiveStart(Model):
    title: str = Field(default="", max_length=200)
    context_id: str | None = None
    sources: list[Literal["mic", "system"]] = Field(default_factory=lambda: ["mic", "system"])
    auto_answer: bool = True


class AskBody(Model):
    question: str = Field(min_length=1, max_length=4000)
    style: Style = "normal"
    # True for an explicit "regenerate": always make a new answer.
    regenerate: bool = False


Publish = Callable[[str, object], Awaitable[None]]


class LiveManager:
    def __init__(self, db: Database, settings: SettingsRepo, contexts: ContextRepo, hub: ProviderManager,
                 stt: TranscriptionService, publish: Publish, status: PipelineStatus | None = None):
        self.db, self.settings, self.contexts, self.hub, self.stt, self.publish = db, settings, contexts, hub, stt, publish
        self.status = status or PipelineStatus(publish)
        self.store = TranscriptStore()
        self.session: dict | None = None
        self._turn = TurnBuffer()
        self._turn_timer: asyncio.TimerHandle | None = None
        self._answers: deque[dict] = deque(maxlen=50)
        self._questions: deque[dict] = deque(maxlen=100)
        self._answer_task: asyncio.Task | None = None
        self._ids = itertools.count(1)

    # ── lifecycle ────────────────────────────────────────────────────────────
    @property
    def active(self) -> bool:
        return self.session is not None and self.session["status"] != "stopped"

    async def start(self, body: LiveStart) -> dict:
        if self.active:
            await self.stop()
        s = self.settings.get()
        store = s.privacy.store_sessions_locally
        ctx = self.contexts.get(body.context_id)
        provider = s.ai.provider
        model = s.ai.openai.model if provider == "openai" else s.ai.ollama.model
        title = body.title or (f"{ctx.role} — {ctx.company}".strip(" —") if ctx else "") or "Live interview"
        sid = str(uuid.uuid4())
        if store:
            with self.db.tx() as c:
                c.execute(
                    "INSERT INTO sessions(id, kind, title, metadata) VALUES (?, 'live', ?, ?)",
                    (sid, title, json.dumps({"contextId": body.context_id, "provider": provider, "model": model, "sources": body.sources})),
                )
        self.session = {
            "id": sid, "title": title, "status": "running", "startedAt": time.time(), "stored": store,
            "contextId": body.context_id, "sources": body.sources, "autoAnswer": body.auto_answer,
            "interviewerSource": "system" if "system" in body.sources else "mic",
            "provider": provider, "model": model,
        }
        self._turn = TurnBuffer()
        self.store = TranscriptStore(echo_suppression=set(body.sources) == {"mic", "system"})
        self.status.reset()
        self._answers.clear()
        self._questions.clear()
        self.stt.start()
        await self.publish("live.state", self.state())
        return self.state()

    async def set_paused(self, paused: bool) -> dict:
        if not self.active:
            raise ValueError("no live session")
        self.session["status"] = "paused" if paused else "running"
        self.stt.set_paused(paused)
        self._cancel_turn_timer()
        self._turn = TurnBuffer()
        await self.publish("live.state", self.state())
        return self.state()

    async def stop(self) -> dict:
        if not self.session:
            return self.state()
        self.stt.stop()
        self._cancel_turn_timer()
        self.cancel_answer()
        self.session["status"] = "stopped"
        self.session["endedAt"] = time.time()
        if self.session["stored"]:
            with self.db.tx() as c:
                c.execute("UPDATE sessions SET ended_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id = ?", (self.session["id"],))
        await self.publish("live.state", self.state())
        await self.publish("sessions.changed", None)
        return self.state()

    def cancel_answer(self) -> bool:
        """Stop the answer being generated (its HTTP request is closed)."""
        if self._answer_task and not self._answer_task.done():
            self._answer_task.cancel()
            return True
        return False

    def state(self) -> dict:
        return {
            "session": self.session,
            "questions": list(self._questions),
            "answers": list(self._answers),
            "pipeline": self.status.snapshot(),
        }

    # ── transcripts ─────────────────────────────────────────────────────────
    async def on_transcript(self, evt: dict) -> dict:
        """Called for every transcript event while a session is active.
        Returns the (possibly enriched) event to publish."""
        if not self.active or self.session["status"] != "running":
            return evt
        d = dict(evt["data"])
        d["sessionId"] = self.session["id"]
        is_interviewer = d["source"] == self.session["interviewerSource"]
        if evt["type"] == "transcript.partial":
            if is_interviewer and not d.get("empty"):
                self._cancel_turn_timer()  # still talking
            return {**evt, "data": d}
        if d.get("empty") or not d["text"]:
            if is_interviewer and self._turn:
                self._schedule_turn_close()
            return {**evt, "data": d}
        decision = self.store.check(d["source"], d["text"], d["startMs"], d["endMs"], d["utteranceId"])
        if not decision.accepted:
            # Not stored, not used for questions; the UI drops the caption.
            self.status.count_drop("echoes" if decision.reason == "echo" else "duplicates")
            d["duplicate"] = decision.reason
            d["duplicateOf"] = decision.duplicate_of.utterance_id if decision.duplicate_of else None
            if is_interviewer and self._turn:
                self._schedule_turn_close()
            return {**evt, "data": d}
        seg_id = None
        if self.session["stored"]:
            with self.db.tx() as c:
                seg_id = c.execute(
                    "INSERT INTO transcript_segments(session_id, source, speaker, text, language, start_ms, end_ms) VALUES (?,?,?,?,?,?,?)",
                    (self.session["id"], d["source"], d["speaker"], d["text"], d.get("language"), d["startMs"], d["endMs"]),
                ).lastrowid
                if d.get("language"):
                    c.execute("UPDATE sessions SET language = COALESCE(language, ?) WHERE id = ?", (d["language"], self.session["id"]))
        d["segmentId"] = seg_id
        self.store.add(Segment(d["source"], d["speaker"], d["text"], d["startMs"], d["endMs"], d["utteranceId"], seg_id))
        for echo in decision.remove:  # mic copies of this interviewer line that arrived first
            await self._retract(echo)
        if is_interviewer:
            # Turns are split on gaps in the *audio* timeline, so transcription
            # latency can never merge two separate questions.
            if self._turn and self._turn.end_ms is not None and d["startMs"] - self._turn.end_ms >= TURN_GAP_S * 1000:
                self._cancel_turn_timer()
                await self.close_turn()
            self._turn.add(d["text"], seg_id, d["startMs"], d["endMs"])
            self.status.detecting_waiting(self._turn.text)
            self._schedule_turn_close()
        return {**evt, "data": d}

    async def _retract(self, seg: Segment) -> None:
        self.store.remove(seg)
        self.status.count_drop("echoes")
        if seg.segment_id is not None and self.session and self.session["stored"]:
            with self.db.tx() as c:
                c.execute("DELETE FROM transcript_segments WHERE id = ?", (seg.segment_id,))
        await self.publish("transcript.removed", {"utteranceId": seg.utterance_id, "source": seg.source,
                                                  "segmentId": seg.segment_id, "reason": "echo"})

    def _cancel_turn_timer(self) -> None:
        if self._turn_timer:
            self._turn_timer.cancel()
            self._turn_timer = None

    def _schedule_turn_close(self) -> None:
        """Close the turn once the interviewer has been silent for TURN_GAP_S
        of audio. If that silence has already been received (transcription
        lagged behind), close almost immediately — lower answer latency."""
        self._cancel_turn_timer()
        loop = asyncio.get_running_loop()
        delay = TURN_GAP_S
        src = self.session["interviewerSource"] if self.session else None
        last = self.stt.last_audio_ms(src) if src else None
        if last is not None and self._turn.end_ms is not None and not self.stt.speaking(src):
            delay = max(0.05, TURN_GAP_S - (last - self._turn.end_ms) / 1000)
        self._turn_timer = loop.call_later(delay, lambda: loop.create_task(self.close_turn()))

    async def close_turn(self) -> dict | None:
        self._turn_timer = None
        turn, self._turn = self._turn, TurnBuffer()
        if not turn or not self.active:
            return None
        det = detect(turn.text)
        q = {
            "id": next(self._ids), "text": turn.text, "segmentIds": turn.segment_ids, "startMs": turn.start_ms,
            "endMs": turn.end_ms, "isQuestion": det.is_question, "score": det.score, "reason": det.reason,
        }
        self._questions.append(q)
        self.status.detecting_done(turn.text, det.is_question, q["id"])
        await self.publish("question.detected" if det.is_question else "turn.ignored", q)
        if det.is_question and self.session["autoAnswer"] and self.session["status"] == "running":
            await self.answer(turn.text, "normal", question_id=q["id"])
        return q

    # ── answers ─────────────────────────────────────────────────────────────
    def _existing_answer(self, question: str, style: str, regenerate: bool, provider: str, model: str) -> dict | None:
        now = time.time()
        for prev in reversed(self._answers):
            if prev["style"] != style or prev["status"] not in ("streaming", "done"):
                continue
            if (prev["provider"], prev["model"]) != (provider, model):
                continue  # a different model deserves its own answer
            if similarity(prev["question"], question) < SAME_QUESTION:
                continue
            age = now - prev["createdAt"]
            if regenerate:
                # Only swallow an accidental double click.
                return prev if prev["status"] == "streaming" and age < REGENERATE_DEBOUNCE_S else None
            if age < REUSE_WINDOW_S:
                return prev
        return None

    async def answer(self, question: str, style: Style = "normal", question_id: int | None = None,
                     regenerate: bool = False) -> dict:
        if not self.session:
            raise ValueError("no live session")
        s = self.settings.get()
        provider = s.ai.provider
        model = s.ai.openai.model if provider == "openai" else s.ai.ollama.model
        existing = self._existing_answer(question, style, regenerate, provider, model)
        if existing is not None:
            if question_id is not None and existing.get("questionId") is None:
                existing["questionId"] = question_id
            await self.publish("answer.reused", {"id": existing["id"], "questionId": question_id})
            return existing
        if self._answer_task and not self._answer_task.done():
            self._answer_task.cancel()  # newest question wins
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._answer_task
        a = {"id": f"a{next(self._ids)}", "questionId": question_id, "question": question, "style": style,
             "provider": provider, "model": model, "status": "streaming", "text": "", "error": None,
             "firstTokenMs": None, "latencyMs": None, "createdAt": time.time()}
        self._answers.append(a)
        await self.publish("answer.started", a)
        self.status.generating_started(a)
        self._answer_task = asyncio.create_task(self._stream(a))
        self._answer_task.add_done_callback(lambda t: self._closed_unstarted(t, a))
        return a

    def _closed_unstarted(self, task: asyncio.Task, a: dict) -> None:
        """A task cancelled before it ran never reaches `_stream`'s handlers;
        close its answer here so it can't stay "streaming" forever."""
        if task.cancelled() and a["status"] == "streaming":
            a["status"] = "cancelled"
            self.status.generating_finished(a, "cancelled")
            asyncio.get_running_loop().create_task(self.publish("answer.cancelled", {"id": a["id"]}))

    async def _stream(self, a: dict) -> None:
        ctx = self.contexts.get(self.session.get("contextId")) if self.session else None
        # Resume is included only if the active provider may receive it; otherwise the prompt says it's withheld.
        resume = resume_for_prompt(ctx, self.hub.resume_allowed(), focus=a["question"])
        a["resume"], a["resumeFocus"] = resume.status, resume.focus
        messages = live_answer_messages(a["question"], self.store.recent(), ctx, a["style"], resume)
        max_tokens = style_of(a["style"]).max_tokens
        t0 = time.monotonic()
        buf, last_flush = "", time.monotonic()
        result = StreamResult()
        try:
            async for delta in self.hub.stream(messages, max_tokens=max_tokens, result=result, resume=resume.status == "used"):
                if a["firstTokenMs"] is None:
                    a["firstTokenMs"] = int((time.monotonic() - t0) * 1000)
                a["text"] += delta
                buf += delta
                if time.monotonic() - last_flush >= DELTA_FLUSH_S:
                    await self.publish("answer.delta", {"id": a["id"], "delta": buf})
                    buf, last_flush = "", time.monotonic()
            if buf:
                await self.publish("answer.delta", {"id": a["id"], "delta": buf})
            a["status"], a["latencyMs"] = "done", int((time.monotonic() - t0) * 1000)
            a["model"] = result.model or a["model"]
            a["usage"] = {"inputTokens": result.usage.input_tokens, "outputTokens": result.usage.output_tokens}
            if self.session and self.session["stored"]:
                with self.db.tx() as c:
                    c.execute(
                        "INSERT INTO answers(session_id, question, answer, provider, model, latency_ms, style, first_token_ms) "
                        "VALUES (?,?,?,?,?,?,?,?)",
                        (self.session["id"], a["question"], a["text"], a["provider"], a["model"], a["latencyMs"], a["style"], a["firstTokenMs"]),
                    )
            await self.publish("answer.done", a)
            self.status.generating_finished(a, "done")
        except asyncio.CancelledError:
            a["status"] = "cancelled"
            self.status.generating_finished(a, "cancelled")
            await self.publish("answer.cancelled", {"id": a["id"]})
            raise
        except ProviderError as e:
            a["status"], a["error"] = "error", e.to_dict()
            self.status.generating_finished(a, "error")
            self.status.error("answer", e.message, e.kind)
            await self.publish("answer.error", {"id": a["id"], "error": e.to_dict()})
        except Exception as e:  # never kill the session over one answer
            log.exception("answer failed")
            a["status"], a["error"] = "error", {"kind": "server", "message": str(e)}
            self.status.generating_finished(a, "error")
            self.status.error("answer", str(e), "server")
            await self.publish("answer.error", {"id": a["id"], "error": a["error"]})
