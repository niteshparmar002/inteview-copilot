"""REST + WebSocket routes for contexts, providers, speech, live and mock modes."""

from __future__ import annotations

import base64
import binascii
import json
import logging
from typing import TYPE_CHECKING, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import Field

from .audio_frames import FrameError, decode_frame
from .contexts import ContextIn
from .documents import DocumentError
from .live import AskBody, LiveStart
from .ai import ProviderError
from .mock import AnswerBody, MockStart
from .ai.prompts import CATEGORIES, CRITERIA, DIFFICULTIES, EXPERIENCE, RESUME_CATEGORY
from .resume.models import ResumeProfile
from .resume.service import NoResume, PrepareBody, QuestionsBody, ResumeTextBody
from .settings import Model

if TYPE_CHECKING:
    from .api import Context

log = logging.getLogger(__name__)


class ResumeUpload(Model):
    filename: str = Field(max_length=255)
    data_base64: str


class PausedBody(Model):
    paused: bool


def provider_http(e: ProviderError) -> HTTPException:
    status = {"config": 400, "consent": 403, "auth": 401, "connection": 502, "timeout": 504, "model": 400,
              "rate_limit": 429, "cancelled": 409}.get(e.kind, 502)
    return HTTPException(status, {"kind": e.kind, "message": e.message})


def register_features(app: FastAPI, ctx: Context, auth, check_token) -> None:
    # ── interview contexts ──────────────────────────────────────────────────
    @app.get("/contexts")
    def list_contexts(c: Context = Depends(auth)):
        return [x.model_dump(by_alias=True) for x in c.contexts.list()]

    @app.post("/contexts", status_code=201)
    def create_context(body: ContextIn, c: Context = Depends(auth)):
        return c.contexts.create(body).model_dump(by_alias=True)

    @app.put("/contexts/{cid}")
    def update_context(cid: str, body: ContextIn, c: Context = Depends(auth)):
        x = c.contexts.update(cid, body)
        if not x:
            raise HTTPException(404, "context not found")
        return x.model_dump(by_alias=True)

    @app.delete("/contexts/{cid}", status_code=204)
    def delete_context(cid: str, c: Context = Depends(auth)) -> None:
        if not c.contexts.delete(cid):
            raise HTTPException(404, "context not found")

    # ── resume context (extracted & structured locally; see resume/service.py) ─
    def _ctx_or_404(x):
        if not x:
            raise HTTPException(404, "context not found")
        return x.model_dump(by_alias=True)

    @app.put("/contexts/{cid}/resume")
    def upload_resume(cid: str, body: ResumeUpload, c: Context = Depends(auth)):
        try:
            data = base64.b64decode(body.data_base64, validate=True)
            return _ctx_or_404(c.resume.import_file(cid, body.filename, data))
        except binascii.Error:
            raise HTTPException(400, "invalid file encoding") from None
        except DocumentError as e:
            raise HTTPException(422, str(e)) from None

    @app.delete("/contexts/{cid}/resume")
    def delete_resume(cid: str, c: Context = Depends(auth)):
        return _ctx_or_404(c.resume.clear(cid))

    @app.put("/contexts/{cid}/resume/text")
    def put_resume_text(cid: str, body: ResumeTextBody, c: Context = Depends(auth)):
        """Edit (or paste) the raw resume text; by default re-extracts the profile."""
        return _ctx_or_404(c.resume.set_text(cid, body))

    @app.put("/contexts/{cid}/resume/profile")
    def put_resume_profile(cid: str, body: ResumeProfile, c: Context = Depends(auth)):
        """Save the user's corrections to the extracted profile."""
        return _ctx_or_404(c.resume.set_profile(cid, body))

    @app.post("/contexts/{cid}/resume/reparse")
    def reparse_resume(cid: str, c: Context = Depends(auth)):
        try:
            return _ctx_or_404(c.resume.reparse(cid))
        except NoResume as e:
            raise HTTPException(409, str(e)) from None

    @app.post("/contexts/{cid}/resume/prepare")
    async def prepare_resume_answer(cid: str, body: PrepareBody, c: Context = Depends(auth)):
        try:
            return await c.resume.prepare(cid, body)
        except KeyError:
            raise HTTPException(404, "context not found") from None
        except NoResume as e:
            raise HTTPException(409, str(e)) from None
        except ProviderError as e:
            raise provider_http(e) from None

    @app.post("/contexts/{cid}/resume/questions")
    async def resume_questions(cid: str, body: QuestionsBody, c: Context = Depends(auth)):
        try:
            return await c.resume.questions(cid, body)
        except KeyError:
            raise HTTPException(404, "context not found") from None
        except NoResume as e:
            raise HTTPException(409, str(e)) from None
        except ProviderError as e:
            raise provider_http(e) from None

    # ── providers ───────────────────────────────────────────────────────────
    @app.get("/providers/{pid}/models")
    async def provider_models(pid: Literal["ollama", "openai"], c: Context = Depends(auth)):
        try:
            return {"models": await c.llm.build(pid).list_models()}
        except ProviderError as e:
            raise provider_http(e) from None

    @app.get("/providers/{pid}/health")
    async def provider_health(pid: Literal["ollama", "openai"], c: Context = Depends(auth)):
        """Health check: reachability, latency, model availability. Sends no interview content."""
        return await c.llm.health(pid)

    @app.post("/providers/{pid}/test")
    async def provider_test(pid: Literal["ollama", "openai"], c: Context = Depends(auth)):
        """Connection test for the Settings page (a health check plus session stats)."""
        return await c.llm.health(pid) | {"stats": c.llm.stats_dict(pid)}

    @app.post("/ai/cancel")
    async def ai_cancel(c: Context = Depends(auth)):
        """Cancel every in-flight AI request (live answer, mock planning, resume tools)."""
        return {"cancelled": c.llm.cancel_all()}

    # ── speech ──────────────────────────────────────────────────────────────
    @app.get("/stt/status")
    def stt_status(c: Context = Depends(auth)):
        return c.whisper.status() | {"frames": c.stt.frames, "enabled": c.stt.enabled}

    @app.post("/stt/preload")
    def stt_preload(c: Context = Depends(auth)):
        s = c.settings.get().stt
        c.whisper.configure(s.model.value, s.device, s.compute_type)
        c.whisper.preload()
        return c.whisper.status()

    @app.post("/stt/listen")
    async def stt_listen(body: PausedBody, c: Context = Depends(auth)):
        """Transcribe incoming audio without a live session (mock voice answers)."""
        if body.paused:
            if not c.live.active:
                c.stt.stop()
        else:
            c.stt.start()
        return {"enabled": c.stt.enabled}

    # ── live interview ──────────────────────────────────────────────────────
    @app.post("/live/start")
    async def live_start(body: LiveStart, c: Context = Depends(auth)):
        return await c.live.start(body)

    @app.post("/live/stop")
    async def live_stop(c: Context = Depends(auth)):
        return await c.live.stop()

    @app.post("/live/pause")
    async def live_pause(body: PausedBody, c: Context = Depends(auth)):
        try:
            return await c.live.set_paused(body.paused)
        except ValueError as e:
            raise HTTPException(409, str(e)) from None

    @app.get("/pipeline/status")
    def pipeline_status(c: Context = Depends(auth)):
        """Snapshot of every stage plus queue/drop counters (for diagnostics)."""
        return c.pipeline.snapshot() | {
            "events": c.hub.stats(),
            "stt": c.whisper.status(),
            "frames": {"received": c.stt.frames, "duplicates": c.stt.guard.duplicates, "trimmed": c.stt.guard.trimmed},
            "ai": {"inflight": c.llm.inflight},
        }

    @app.get("/live/state")
    def live_state(c: Context = Depends(auth)):
        return c.live.state()

    @app.post("/live/answer/cancel")
    async def live_answer_cancel(c: Context = Depends(auth)):
        return {"cancelled": c.live.cancel_answer()}

    @app.post("/live/ask")
    async def live_ask(body: AskBody, c: Context = Depends(auth)):
        if not c.live.session:
            raise HTTPException(409, "Start a live session first.")
        return await c.live.answer(body.question, body.style, regenerate=body.regenerate)

    # ── mock interview ──────────────────────────────────────────────────────
    @app.get("/mock/options")
    def mock_options(c: Context = Depends(auth)):
        return {"categories": CATEGORIES, "resumeCategory": RESUME_CATEGORY, "difficulties": DIFFICULTIES, "experience": EXPERIENCE,
                "criteria": [{"key": k, "label": label} for k, label in CRITERIA]}

    @app.post("/mock/start")
    async def mock_start(body: MockStart, c: Context = Depends(auth)):
        try:
            out = await c.mock.start(body)
        except ProviderError as e:
            raise provider_http(e) from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        await c.hub.publish("sessions.changed")
        return out

    @app.get("/mock/{sid}")
    def mock_get(sid: str, c: Context = Depends(auth)):
        try:
            return c.mock.get(sid)
        except KeyError:
            raise HTTPException(404, "mock interview not found") from None

    @app.post("/mock/{sid}/answer")
    async def mock_answer(sid: str, body: AnswerBody, c: Context = Depends(auth)):
        try:
            return await c.mock.answer(sid, body)
        except KeyError:
            raise HTTPException(404, "mock interview not found") from None
        except ValueError as e:
            raise HTTPException(409, str(e)) from None
        except ProviderError as e:
            raise provider_http(e) from None

    @app.post("/mock/{sid}/finish")
    async def mock_finish(sid: str, c: Context = Depends(auth)):
        try:
            out = await c.mock.finish(sid)
        except KeyError:
            raise HTTPException(404, "mock interview not found") from None
        await c.hub.publish("sessions.changed")
        return out

    # ── session history detail ──────────────────────────────────────────────
    @app.get("/sessions/{sid}/detail")
    def session_detail(sid: str, c: Context = Depends(auth)):
        rows = c.db.query("SELECT * FROM sessions WHERE id = ?", (sid,))
        if not rows:
            raise HTTPException(404, "session not found")
        s = dict(rows[0])
        out = {"id": s["id"], "kind": s["kind"], "title": s["title"], "language": s["language"],
               "startedAt": s["started_at"], "endedAt": s["ended_at"], "metadata": json.loads(s["metadata"] or "{}")}
        if s["kind"] == "mock":
            out["mock"] = c.mock.get(sid)
        else:
            out["segments"] = [
                {"id": r["id"], "source": r["source"], "speaker": r["speaker"], "text": r["text"],
                 "language": r["language"], "startMs": r["start_ms"], "endMs": r["end_ms"]}
                for r in c.db.query("SELECT * FROM transcript_segments WHERE session_id = ? ORDER BY start_ms, id", (sid,))
            ]
            out["answers"] = [
                {"id": r["id"], "question": r["question"], "answer": r["answer"], "provider": r["provider"], "model": r["model"],
                 "latencyMs": r["latency_ms"], "style": r["style"], "createdAt": r["created_at"]}
                for r in c.db.query("SELECT * FROM answers WHERE session_id = ? ORDER BY id", (sid,))
            ]
        return out

    # ── audio ingest (binary frames from the Tauri shell) ──────────────────
    @app.websocket("/ws/audio")
    async def ws_audio(socket: WebSocket, token: str | None = Query(None)) -> None:
        if not check_token(token, ctx.token):
            await socket.close(code=4401)
            return
        await socket.accept()
        bad = 0
        try:
            while True:
                data = await socket.receive_bytes()
                try:
                    ctx.stt.ingest(decode_frame(data))
                except FrameError:
                    bad += 1
                    if bad in (1, 100):
                        log.warning("dropping malformed audio frame(s)")
        except WebSocketDisconnect:
            pass
