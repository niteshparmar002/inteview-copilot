"""FastAPI application factory.

Security model: the server binds to 127.0.0.1 on a random port and every
request (REST and WebSocket) must carry the per-launch token that the Tauri
shell generated. Other local processes and web pages cannot use it.
"""

from __future__ import annotations

import hmac
import platform
import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from . import __version__
from .db import Database
from .events import EventHub
from .ai.openai_provider import model_supports_temperature
from .privacy import CLOUD_DISCLOSURE, RESUME_DISCLOSURE, is_cloud, may_send_resume
from .secrets import SecretVault
from .sessions import SessionCreate, SessionRepo, SessionSummary
from .settings import Settings, SettingsRepo, WhisperModel

# Tauri webview origins: macOS/Linux, Windows, and the Vite dev server.
DEFAULT_ORIGINS = ["tauri://localhost", "http://tauri.localhost", "https://tauri.localhost", "http://localhost:1420"]


if TYPE_CHECKING:
    from .contexts import ContextRepo
    from .live import LiveManager
    from .ai import ProviderManager
    from .mock import MockEngine
    from .pipeline.status import PipelineStatus
    from .resume.service import ResumeContextService
    from .stt.engine import WhisperEngine
    from .stt.service import TranscriptionService


@dataclass
class Context:
    token: str
    data_dir: Path
    db: Database
    settings: SettingsRepo
    sessions: SessionRepo
    vault: SecretVault
    hub: EventHub
    # Feature services (wired in main.build_context).
    contexts: ContextRepo = field(default=None)  # type: ignore[assignment]
    llm: ProviderManager = field(default=None)  # type: ignore[assignment]
    whisper: WhisperEngine = field(default=None)  # type: ignore[assignment]
    stt: TranscriptionService = field(default=None)  # type: ignore[assignment]
    live: LiveManager = field(default=None)  # type: ignore[assignment]
    mock: MockEngine = field(default=None)  # type: ignore[assignment]
    resume: ResumeContextService = field(default=None)  # type: ignore[assignment]
    pipeline: PipelineStatus = field(default=None)  # type: ignore[assignment]
    loop: asyncio.AbstractEventLoop | None = None
    extras: dict[str, Any] = field(default_factory=dict)


def _check(token: str | None, expected: str) -> bool:
    return token is not None and hmac.compare_digest(token.encode(), expected.encode())


def create_app(ctx: Context, allowed_origins: list[str] | None = None) -> FastAPI:
    app = FastAPI(title="Interview Copilot backend", version=__version__, docs_url=None, redoc_url=None)
    app.state.ctx = ctx
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins or DEFAULT_ORIGINS,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    def auth(request: Request) -> Context:
        header = request.headers.get("authorization", "")
        token = header[7:] if header.lower().startswith("bearer ") else None
        if not _check(token, ctx.token):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid token")
        return ctx

    # ── health / system ─────────────────────────────────────────────────────
    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/system")
    def system(c: Context = Depends(auth)) -> dict:
        from .stt import resources
        from .stt_probe import probe

        stt = probe()
        return {
            "version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dataDir": str(c.data_dir),
            "dbPath": str(c.db.path),
            "schemaVersion": c.db.schema_version,
            "stt": {
                "engine": "faster-whisper",
                "models": [m.value for m in WhisperModel],
                "cudaDevices": stt.get("cudaDevices", 0),
                "probe": stt,
                "status": c.whisper.status() if c.whisper else None,
                "memory": resources.report(),
            },
        }

    # ── settings ────────────────────────────────────────────────────────────
    @app.get("/settings")
    def get_settings(c: Context = Depends(auth)) -> dict:
        return c.settings.get().dump()

    @app.put("/settings")
    async def put_settings(request: Request, c: Context = Depends(auth)) -> dict:
        try:
            new = Settings.model_validate(await request.json())
        except ValidationError as e:
            raise HTTPException(422, e.errors(include_url=False, include_context=False)) from None
        saved = c.settings.save(new).dump()
        await c.hub.publish("settings.updated", saved)
        return saved

    # ── providers / privacy ─────────────────────────────────────────────────
    @app.get("/providers")
    def providers(c: Context = Depends(auth)) -> dict:
        s = c.settings.get()
        return {
            "active": s.ai.provider,
            "cloudConsent": s.privacy.cloud_consent,
            "disclosure": CLOUD_DISCLOSURE,
            "resumeConsent": s.privacy.resume_cloud_consent,
            "resumeDisclosure": RESUME_DISCLOSURE,
            # Will the active provider receive resume content right now?
            "resumeAllowed": may_send_resume(s, s.ai.provider),
            "providers": [
                {"id": "ollama", "isCloud": is_cloud(s, "ollama"), "needsKey": False, "hasKey": False,
                 "model": s.ai.ollama.model, "supportsTemperature": True,
                 "stats": c.llm.stats_dict("ollama") if c.llm else None},
                {"id": "openai", "isCloud": True, "needsKey": True, "hasKey": c.vault.has("openai"),
                 "model": s.ai.openai.model, "supportsTemperature": model_supports_temperature(s.ai.openai.model),
                 "stats": c.llm.stats_dict("openai") if c.llm else None},
            ],
        }

    # ── sessions ────────────────────────────────────────────────────────────
    @app.get("/sessions", response_model=list[SessionSummary], response_model_by_alias=True)
    def list_sessions(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), c: Context = Depends(auth)):
        return c.sessions.list(limit, offset)

    @app.post("/sessions", response_model=SessionSummary, response_model_by_alias=True, status_code=201)
    async def create_session(body: SessionCreate, c: Context = Depends(auth)):
        s = c.sessions.create(body)
        await c.hub.publish("sessions.changed")
        return s

    @app.get("/sessions/{sid}", response_model=SessionSummary, response_model_by_alias=True)
    def get_session(sid: str, c: Context = Depends(auth)):
        s = c.sessions.get(sid)
        if s is None:
            raise HTTPException(404, "session not found")
        return s

    @app.delete("/sessions/{sid}", status_code=204)
    async def delete_session(sid: str, c: Context = Depends(auth)) -> None:
        if not c.sessions.delete(sid):
            raise HTTPException(404, "session not found")
        await c.hub.publish("sessions.changed")

    @app.delete("/sessions")
    async def delete_all_sessions(confirm: str = Query(...), c: Context = Depends(auth)) -> dict:
        if confirm != "DELETE_ALL":
            raise HTTPException(400, "pass confirm=DELETE_ALL")
        n = c.sessions.delete_all()
        await c.hub.publish("sessions.changed")
        return {"deleted": n}

    from .features import register_features

    register_features(app, ctx, auth, _check)

    # ── realtime ────────────────────────────────────────────────────────────
    @app.websocket("/ws")
    async def ws(socket: WebSocket, token: str | None = Query(None)) -> None:
        # Browsers can't set headers on WebSocket, so the token rides in the query
        # string. The server is loopback-only and the token is per-launch.
        if not _check(token, ctx.token):
            await socket.close(code=4401)
            return
        await socket.accept()
        await ctx.hub.add(socket)
        try:
            ctx.hub.send(socket, "hello", {"version": __version__})
            while True:
                msg = await socket.receive_json()
                if msg.get("type") == "ping":
                    ctx.hub.send(socket, "pong")
        except WebSocketDisconnect:
            pass
        finally:
            await ctx.hub.remove(socket)

    return app
